#!/usr/bin/env python3
"""Define every experiment of the paper and run its stages.

The registry below is the single source of truth: which models exist, how their
recipes compose, and how many epochs they train. Each stage is one command, and
`script` writes those commands into a shell script that can be read, edited and
resumed. With --missing, a stage skips work whose result already exists.

    experiments.py list
    experiments.py recipes
    experiments.py script train --missing --seeds 42
    experiments.py run float --experiment paper_navir_video --seed 42

Stages in pipeline order:
    float, ptq, qat             training (ptq quantizes the best float checkpoint)
    evaluate                    WER of every trained stage in Keras
    export                      TFLite exports and fresh Akida conversions
    evaluate-exports            WER of the TFLite exports
    evaluate-host               WER in the Akida software runtime (no device)
    evaluate-chip               WER with the encoders on the AKD1000 (needs the Pi)
    pi-smoke, pi-measure        Raspberry Pi timing and energy (needs the Pi and meter)
"""
import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# NAVIR_ARTIFACTS redirects all outputs, so a dry run cannot touch real results.
ARTIFACTS = Path(os.environ.get('NAVIR_ARTIFACTS', ROOT / 'artifacts')).resolve()
RECIPES = ARTIFACTS / 'resolved-recipes'
SCRIPTS = ARTIFACTS / 'experiment-scripts'
EVALUATION = ARTIFACTS / 'evaluation/generated'
BUNDLES = ARTIFACTS / 'pi/bundles'
DEFAULT_SEED = 42
PYTHON = sys.executable
CONDITIONS = ('clean', 'snr0', 'snr-5', 'snr-10', 'snr-15')
SNR = {'clean': None, 'snr0': 0.0, 'snr-5': -5.0, 'snr-10': -10.0, 'snr-15': -15.0}
GRAMMARS = {'grid': ROOT / 'GRID_dataset/parsed_command_words_GRID.txt',
            'navir': ROOT / 'NAVIR_dataset/parsed_command_words_NAVIR.txt'}
PAPER_SPLITS = ('grid_unseen', 'grid_overlap', 'navir', 'navir_unseen')
MODALITIES = ('clean_audio', 'noisy_audio', 'video', 'clean_audio_video', 'noisy_audio_video')
ANN_BASE = 'recipes/resubmission/grid_unseen_shufflenetv2_dstcn.yaml'
MOBILE_AV = 'recipes/resubmission/architectures/mobilenetv2_bcresnet3.yaml'
MOBILE_V = 'recipes/resubmission/architectures/mobilenetv2_dstcn.yaml'
ANN_VIDEO = 'recipes/resubmission/modalities/video.yaml'
ANN_SPLITS = {'grid_unseen': [], 'grid_overlap': ['recipes/resubmission/splits/grid_overlap.yaml'],
              'navir_overlap': ['recipes/resubmission/splits/navir_overlap.yaml'],
              'navir_unseen_fold_05': ['recipes/resubmission/splits/navir_overlap.yaml',
                                       'recipes/resubmission/splits/navir_unseen.yaml']}


@dataclass
class Experiment:
    """A trainable model. `qat` adds the post-training quantization and QAT stages."""
    name: str
    folder: str
    files: list
    overrides: list = field(default_factory=list)
    qat_files: list = field(default_factory=list)
    qat_epochs: int = 0
    qat: bool = False
    audio: bool = True
    dataset: str = 'grid'


def budgets(split, modality):
    """Epoch rule: clean-audio GRID models converge early, everything else trains longer."""
    if split.startswith('navir'):
        return 200, 200
    return (30, 15) if modality in ('clean_audio', 'clean_audio_video') else (100, 100)


def registry():
    experiments = {}

    def add(experiment):
        experiments[experiment.name] = experiment

    for split in PAPER_SPLITS:
        for modality in MODALITIES:
            float_epochs, qat_epochs = budgets(split, modality)
            add(Experiment(
                f'paper_{split}_{modality}', f'paper/{split}/{modality}',
                [f'recipes/paper/{split}.yaml', f'recipes/paper/modalities/{modality}.yaml'],
                [f'training_params.epochs={float_epochs}'], [f'recipes/paper/qat/{split}.yaml'], qat_epochs, True,
                modality != 'video', 'navir' if split.startswith('navir') else 'grid'))
    # Leave-one-speaker-out folds. Fold 05 is the paper_navir_unseen_* family above.
    for fold in ('01', '02', '03', '04', '06'):
        add(Experiment(
            f'paper_navir_cv_fold_{fold}_noisy_audio_video', f'paper/navir_cv/fold_{fold}/noisy_audio_video',
            ['recipes/paper/navir_unseen.yaml', 'recipes/paper/modalities/noisy_audio_video.yaml',
             f'recipes/paper/splits/navir_cv/fold_{fold}.yaml'], dataset='navir'))
    # Software ablations on the shared 30-epoch GRID-unseen panel. Their baselines are
    # 30-epoch fits of the concat. and 15/5 settings, so results compare within the panel.
    base, av, video, audio = ('recipes/paper/grid_unseen.yaml', 'recipes/paper/modalities/noisy_audio_video.yaml',
                              'recipes/paper/modalities/video.yaml', 'recipes/paper/modalities/noisy_audio.yaml')
    short = ['training_params.epochs=30']
    add(Experiment('ablation_baseline_av', 'ablation/baseline_av', [base, av], short))
    add(Experiment('ablation_baseline_video', 'ablation/baseline_video', [base, video], short, audio=False))
    for name in ('sum', 'gated'):
        add(Experiment(f'ablation_fusion_{name}', f'ablation/fusion_{name}',
                       [base, av, f'recipes/resubmission/akida/fusion/{name}.yaml'], short))
    for name, window, overlap in (('12_5', 12, 7), ('18_5', 18, 13), ('15_10', 15, 5), ('15_2', 15, 13)):
        add(Experiment(f'ablation_window_{name}', f'ablation/window_{name}', [base, video],
                       short + [f'data_params.video_window_size={window}', f'data_params.video_frame_overlap={overlap}'],
                       audio=False))
    # Context widths share the window centres of the widest setting (13 GRID windows).
    for bins in (48, 60, 72):
        add(Experiment(f'ablation_audio_{bins}', f'ablation/audio_{bins}', [base, audio],
                       short + ['data_params.audio_window_reference_size=72', f'data_params.audio_window_size={bins}']))
    # Conventional baselines; their budgets come from the base and split recipes.
    for split, overlays in ANN_SPLITS.items():
        fold = ['data_params.speaker_fold=5'] if 'fold_05' in split else []
        dataset = 'navir' if split.startswith('navir') else 'grid'
        add(Experiment(f'ann_{split}_av', f'conventional/{split}/av', [ANN_BASE, *overlays, MOBILE_AV], fold, dataset=dataset))
        add(Experiment(f'ann_{split}_video', f'conventional/{split}/video', [ANN_BASE, *overlays, MOBILE_V, ANN_VIDEO],
                       fold, audio=False, dataset=dataset))
    add(Experiment('ann_shufflenet_video', 'conventional/shufflenet/video', [ANN_BASE, ANN_VIDEO], audio=False))
    return experiments


# Models deployed on the Pi: modular (all runtimes) and conventional (CPU runtimes).
MODULAR_DEPLOYED = ('paper_grid_unseen_video', 'paper_grid_unseen_noisy_audio_video',
                    'paper_navir_video', 'paper_navir_noisy_audio_video')
CONVENTIONAL_DEPLOYED = ('ann_grid_unseen_video', 'ann_grid_unseen_av', 'ann_shufflenet_video',
                         'ann_navir_overlap_video', 'ann_navir_overlap_av')
EXPORT_ONLY = ('paper_grid_unseen_noisy_audio',)  # exported for its WER, not measured on the Pi


def resolve_recipes():
    """Merge each experiment's recipe files, as the training scripts expect them."""
    from omegaconf import OmegaConf
    RECIPES.mkdir(parents=True, exist_ok=True)
    pipeline = ['data_params.num_parallel_calls=8', 'data_params.prefetch_buffer_size=8',
                'data_params.audio_memory_cache_samples=0', 'data_params.video_memory_cache_samples=0',
                'data_params.noise_memory_cache_clips=0', 'data_params.audio_memory_cache_fraction=0',
                'data_params.video_memory_cache_fraction=0', 'data_params.noise_memory_cache_fraction=0',
                'data_params.blas_threads=1']

    def write(name, folder, files, overrides):
        recipe = OmegaConf.merge(*[OmegaConf.load(ROOT / file) for file in files],
                                 OmegaConf.from_dotlist(pipeline + overrides), {'experiment_name': folder})
        (RECIPES / f'{name}.yaml').write_text(OmegaConf.to_yaml(recipe))

    for experiment in registry().values():
        write(experiment.name, experiment.folder, experiment.files, experiment.overrides)
        if experiment.qat:
            write(f'{experiment.name}_qat', f'{experiment.folder}_qat', experiment.files + experiment.qat_files,
                  [f'training_params.epochs={experiment.qat_epochs}'])
    print('Recipes written to', RECIPES)


def run_metadata(run):
    return json.loads((run / 'run_metadata.json').read_text())


def completed(run):
    path = run / 'training_status.json'
    return path.exists() and json.loads(path.read_text()).get('status') == 'completed'


def find_runs(folder, seed, resume=None, quantize=False):
    """Completed runs of a folder for this seed, newest first."""
    runs = []
    for path in sorted((ARTIFACTS / 'logs/runs' / folder).glob('*/run_metadata.json'), reverse=True):
        arguments = run_metadata(path.parent).get('arguments', {})
        if arguments.get('seed') != seed or bool(arguments.get('quantize')) != quantize:
            continue
        origin = arguments.get('resume_checkpoint')
        if (resume is None) != (origin is None) or (resume and Path(origin).resolve() != Path(resume).resolve()):
            continue
        if completed(path.parent) or (path.parent / 'checkpoints/quantized_only').exists():
            runs.append(path.parent)
    return runs


def best_checkpoint(run):
    """Lowest validation score; the score is part of the checkpoint name."""
    from utils.checkpoint_lineage import best_checkpoint as select
    best = select(run / 'checkpoints')
    if best is None:
        raise FileNotFoundError(f'No best checkpoint in {run}')
    return best


def require_run(folder, seed, **kwargs):
    runs = find_runs(folder, seed, **kwargs)
    if not runs:
        raise FileNotFoundError(f'No completed run in {folder} for seed {seed}; run the earlier stage first')
    return runs[0]


def artifacts_for(experiment, seed):
    """Run and checkpoint of each trained stage: {stage: (run, checkpoint, recipe, is_quantized)}."""
    stages = {}
    runs = find_runs(experiment.folder, seed)
    if not runs:
        return stages
    run = runs[0]
    best = best_checkpoint(run)
    stages['float'] = (run, best)
    if not experiment.qat:
        return stages
    ptq = find_runs(experiment.folder, seed, resume=best, quantize=True)
    if ptq:
        stages['ptq'] = (ptq[0], ptq[0] / 'checkpoints/quantized_only')
        qat = find_runs(f'{experiment.folder}_qat', seed, resume=stages['ptq'][1], quantize=True)
        if qat:
            stages['qat'] = (qat[0], best_checkpoint(qat[0]))
    return stages


def execute(command):
    print('+', shlex.join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, cwd=ROOT)


def train_float(experiment, args):
    if args.missing and find_runs(experiment.folder, args.seed):
        print('Skip, completed:', experiment.name)
        return
    command = [PYTHON, 'scripts/training/train_sentence_pred.py', '--recipe', RECIPES / f'{experiment.name}.yaml',
               '--seed', args.seed, '--calculate-wer']
    execute(command + (['--epochs', args.epochs] if args.epochs else []))


def train_ptq(experiment, args):
    run = require_run(experiment.folder, args.seed)
    best = best_checkpoint(run)
    if args.missing and find_runs(experiment.folder, args.seed, resume=best, quantize=True):
        print('Skip, completed:', experiment.name)
        return
    execute([PYTHON, 'scripts/training/train_sentence_pred.py', '--recipe', run / 'recipe.yaml', '--resume-checkpoint', best,
             '--resume-lr', '--quantize', '--epochs', 0, '--seed', args.seed])


def train_qat(experiment, args):
    float_run = require_run(experiment.folder, args.seed)
    ptq = require_run(experiment.folder, args.seed, resume=best_checkpoint(float_run), quantize=True)
    source = ptq / 'checkpoints/quantized_only'
    if args.missing and find_runs(f'{experiment.folder}_qat', args.seed, resume=source, quantize=True):
        print('Skip, completed:', experiment.name)
        return
    command = [PYTHON, 'scripts/training/train_sentence_pred.py', '--recipe', RECIPES / f'{experiment.name}_qat.yaml',
               '--resume-checkpoint', source, '--resume-lr', '--quantize', '--seed', args.seed, '--calculate-wer']
    execute(command + (['--epochs', args.epochs] if args.epochs else []))


def condition_arguments(condition):
    return ['--condition', 'clean'] if condition == 'clean' else ['--condition', 'snr', '--snr-db', SNR[condition]]


def decoder_arguments(experiment, decoders='grammar'):
    return ['--decoders', decoders, '--grammar', GRAMMARS[experiment.dataset], '--beam-width', 16,
            '--token-beam-size', 12, '--seed', DEFAULT_SEED, '--save-predictions', '--save-logits']


def evaluate(experiment, args):
    """WER of each trained stage. All decoders run where the paper's decoder ablation needs them."""
    for stage, (run, checkpoint) in artifacts_for(experiment, args.seed).items():
        quantized = stage != 'float'
        label = 'quantized' if quantized else 'float'
        folder = experiment.folder if stage != 'qat' else f'{experiment.folder}_qat'
        for condition in CONDITIONS if experiment.audio else ('clean',):
            matched = stage == 'qat' and condition == 'snr-10' and experiment.audio and 'noisy' in experiment.name
            kind = 'matched_decoders' if matched else 'grammar'
            output = EVALUATION / folder / run.name / f'{checkpoint.name}__{label}__{condition}__{kind}.json'
            if args.missing and output.exists():
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            execute([PYTHON, 'scripts/evaluation/evaluate_runtime_variants.py', '--checkpoint', checkpoint,
                     '--recipe', run / 'recipe.yaml', '--output', output,
                     *(['--use-quantized-model', '--quantized-execution', 'graph'] if quantized else []),
                     *decoder_arguments(experiment, 'all' if matched else 'grammar'), *condition_arguments(condition)])


@dataclass
class Bundle:
    """One Pi deployment package, and the (runtime, thread count) pairs measured from it."""
    label: str
    model: str
    run: Path
    checkpoint: Path
    condition: str
    prepared: str
    jobs: list


def bundles(seed, only=None):
    experiments, result = registry(), []
    for name in MODULAR_DEPLOYED + CONVENTIONAL_DEPLOYED + EXPORT_ONLY:
        if only and not re.search(only, name):
            continue
        experiment, stages = experiments[name], artifacts_for(experiments[name], seed)
        condition = 'snr-10' if experiment.audio else 'clean'
        tag = f'{name}_s{seed}_{condition}'
        if 'float' not in stages:
            raise FileNotFoundError(f'{name}: no completed float run for seed {seed}')
        run, checkpoint = stages['float']
        cpu = [(backend, threads) for backend in ('fp32', 'int8', 'keras') for threads in (1, 4)]
        result.append(Bundle(f'{tag}_tflite', name, run, checkpoint, condition, 'fp32 int8 keras',
                             [] if name in EXPORT_ONLY else cpu))
        if name in MODULAR_DEPLOYED:
            if 'qat' not in stages:
                raise FileNotFoundError(f'{name}: no completed QAT run for seed {seed}')
            run, checkpoint = stages['qat']
            result.append(Bundle(f'{tag}_neural', name, run, checkpoint, condition, 'qat', [('qat', 1), ('qat', 4)]))
            result.append(Bundle(f'{tag}_components', name, run, checkpoint, condition, 'host-snn akida',
                                 [('host-snn', 4), ('akida', 4)]))
    return result


def pi_command(bundle, backend=None, threads=4, host='raspberry', meter_host='local', mode='plan', meter_device=None):
    """Arguments of scripts/pi/pi_experiments.py test. Window scope over 12 recordings."""
    smoke = mode == 'smoke'
    command = ['test', '--host', host, '--meter-host', meter_host, '--artifacts', str(ARTIFACTS), '--model', bundle.model,
               '--recipe', str(bundle.run / 'recipe.yaml'), '--checkpoint', str(bundle.checkpoint),
               '--label', bundle.label, '--prepare-backends', bundle.prepared,
               '--backends', backend or bundle.prepared.split()[0], '--scopes', 'window', '--threads', str(threads),
               '--seed', str(DEFAULT_SEED), '--samples', '12', '--repeats', '1', '--warmup', '2' if smoke else '50',
               '--iterations', '3' if smoke else '1000', '--seconds', '0', '--representative-batches', '100']
    if backend == 'qat':
        command += ['--quantized-execution', 'graph', '--require-quantized-graph']
    if SNR[bundle.condition] is not None:
        command += ['--snr-db', str(SNR[bundle.condition])]
    if mode == 'measure':
        command += ['--fnb58-meter', '--meter-seconds', '300', '--meter-settling-seconds', '30']
        if meter_device:
            command += ['--meter-device', meter_device]
    return command


def export_all(args):
    """Build the Pi bundles: 12-recording workload, TFLite exports and fresh Akida conversions."""
    from scripts.pi.pi_experiments import parse_args, prepare
    for bundle in bundles(args.seed, args.only):
        configuration = parse_args(pi_command(bundle))
        _, path = prepare(configuration, configuration.model)
        print('Bundle ready:', path)


def evaluate_exports(args):
    experiments = registry()
    for bundle in bundles(args.seed, args.only):
        if 'fp32' not in bundle.prepared:
            continue
        experiment = experiments[bundle.model]
        for precision in ('fp32', 'int8'):
            model = BUNDLES / bundle.label / f'model_{precision}.tflite'
            for condition in CONDITIONS if experiment.audio else ('clean',):
                output = EVALUATION / 'tflite/pi' / bundle.label / f'model_{precision}/{condition}__matched_decoders.json'
                if args.missing and output.exists():
                    continue
                output.parent.mkdir(parents=True, exist_ok=True)
                execute([PYTHON, 'scripts/evaluation/evaluate_runtime_variants.py', '--tflite-model', model,
                         '--recipe', f'{model}.recipe.yaml', '--output', output,
                         *decoder_arguments(experiment), *condition_arguments(condition)])


def evaluate_host(args):
    """Host SNN WER, through the same converted runner as the measured sessions."""
    experiments = registry()
    for bundle in bundles(args.seed, args.only):
        if 'host-snn' not in bundle.prepared:
            continue
        experiment = experiments[bundle.model]
        for condition in CONDITIONS if experiment.audio else ('clean',):
            output = EVALUATION / 'converted' / bundle.model / condition
            if args.missing and (output / 'report.json').exists():
                continue
            execute([PYTHON, 'scripts/evaluation/evaluate_converted_model.py', '--checkpoint', BUNDLES / bundle.label / 'checkpoint',
                     '--mode', 'cpu', '--recipe', bundle.run / 'recipe.yaml', '--grammar', GRAMMARS[experiment.dataset],
                     *condition_arguments(condition), '--output', output])


def chip_models(seed, only=None):
    """Models that scripts/evaluation/evaluate_on_akd1000.py runs on the chip."""
    experiments = registry()
    return {bundle.model: dict(bundle=bundle.label, recipe=bundle.run / 'recipe.yaml',
                               grammar=GRAMMARS[experiments[bundle.model].dataset], audio=experiments[bundle.model].audio,
                               conditions=list(CONDITIONS if experiments[bundle.model].audio else ('clean',)))
            for bundle in bundles(seed, only) if 'host-snn' in bundle.prepared}


def pi_measure(args, mode):
    from scripts.pi.pi_experiments import _test_model, ensure_pi_idle, open_meter, parse_args
    state_dir = ARTIFACTS / 'benchmarks/pi/measurement-state'
    state_path = state_dir / f'status_seed{args.seed}.json'
    state = json.loads(state_path.read_text()) if state_path.exists() and mode == 'measure' else {}
    queue = [(f'{bundle.label}__{backend}__t{threads}',
              pi_command(bundle, backend, threads, args.host, args.meter_host, mode, args.meter_device))
             for bundle in bundles(args.seed, args.only) for backend, threads in bundle.jobs]
    pending = [job for job in queue if not args.missing or state.get(job[0]) != 'completed']
    print(f'{len(pending)} of {len(queue)} jobs pending ({mode}).', flush=True)

    def run_queue(meter=None):
        for key, command in pending:
            print('==>', key, flush=True)
            ensure_pi_idle(args.host)
            _test_model(parse_args(command), meter)
            if mode == 'measure':
                state[key] = 'completed'
                state_dir.mkdir(parents=True, exist_ok=True)
                state_path.write_text(json.dumps(state, indent=2) + '\n')

    if not pending:
        return
    if mode == 'smoke':
        run_queue()
        return
    import time
    state_dir.mkdir(parents=True, exist_ok=True)
    trace = state_dir / f'meter-preflight-{time.strftime("%Y%m%dT%H%M%S")}.jsonl'
    # One continuous meter session, so every job shares the same acquisition setup.
    try:
        with open_meter(parse_args(pending[0][1]), trace) as meter:
            run_queue(meter)
    except RuntimeError as error:
        # The FNB58 occasionally freezes; only a power cycle clears it.
        if not re.search('fnb58|meter', str(error), re.IGNORECASE):
            raise
        raise SystemExit(f'{error}\n\nThe power meter stopped responding. Power-cycle it, check that no benchmark is '
                         'still running on the Pi, and run make pi-measure-missing to resume.') from error


PER_EXPERIMENT = {'float': train_float, 'ptq': train_ptq, 'qat': train_qat, 'evaluate': evaluate}
GLOBAL_STAGES = {'export': export_all, 'evaluate-exports': evaluate_exports, 'evaluate-host': evaluate_host}
SCRIPT_STAGES = {'train': ('float', 'ptq', 'qat'), 'evaluate': ('evaluate',), 'export': ('export',),
                 'evaluate-exports': ('evaluate-exports',), 'evaluate-host': ('evaluate-host',),
                 'evaluate-chip': ('evaluate-chip',), 'pi-smoke': ('pi-smoke',), 'pi-measure': ('pi-measure',)}


def write_script(args):
    """Write one stage group as a shell script; re-running it with --missing resumes it."""
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    flags = ' --missing' if args.missing else ''
    lines = ['#!/usr/bin/env bash', '# Generated by scripts/experiments.py; regenerate rather than edit.',
             'set -euo pipefail', f'cd {shlex.quote(str(ROOT))}']
    runner = f'{shlex.quote(PYTHON)} scripts/experiments.py run'
    for seed in args.seeds:
        for stage in SCRIPT_STAGES[args.stage]:
            if stage in PER_EXPERIMENT:
                for experiment in registry().values():
                    if args.only and not re.search(args.only, experiment.name):
                        continue
                    if stage in ('ptq', 'qat') and not experiment.qat:
                        continue
                    lines.append(f'{runner} {stage} --experiment {experiment.name} --seed {seed}{flags}')
            else:
                only = f' --only {shlex.quote(args.only)}' if args.only else ''
                lines.append(f'{runner} {stage} --seed {seed}{flags}{only}')
    path = SCRIPTS / f'{args.stage}{"_missing" if args.missing else ""}.sh'
    path.write_text('\n'.join(lines) + '\n')
    path.chmod(0o755)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    commands.add_parser('recipes')
    script = commands.add_parser('script')
    script.add_argument('stage', choices=SCRIPT_STAGES)
    script.add_argument('--missing', action='store_true')
    script.add_argument('--seeds', nargs='+', type=int, default=[DEFAULT_SEED])
    script.add_argument('--only', help='Regular expression selecting experiment names')
    run = commands.add_parser('run')
    run.add_argument('stage', choices=[*PER_EXPERIMENT, *GLOBAL_STAGES, 'evaluate-chip', 'pi-smoke', 'pi-measure'])
    run.add_argument('--experiment')
    run.add_argument('--seed', type=int, default=DEFAULT_SEED)
    run.add_argument('--missing', action='store_true')
    run.add_argument('--only', help='Regular expression selecting models (stages over all deployed models)')
    run.add_argument('--epochs', type=int, help='Override the epoch budget (dry runs only)')
    run.add_argument('--host', default='raspberry')
    run.add_argument('--meter-host', default='local')
    run.add_argument('--meter-device')
    args = parser.parse_args()
    if args.command == 'list':
        for experiment in registry().values():
            print(experiment.name)
    elif args.command == 'recipes':
        resolve_recipes()
    elif args.command == 'script':
        write_script(args)
    elif args.stage in PER_EXPERIMENT:
        PER_EXPERIMENT[args.stage](registry()[args.experiment], args)
    elif args.stage in GLOBAL_STAGES:
        GLOBAL_STAGES[args.stage](args)
    elif args.stage == 'evaluate-chip':
        execute([PYTHON, 'scripts/evaluation/evaluate_on_akd1000.py', 'all', '--seed', args.seed, '--host', args.host,
                 *(['--only', args.only] if args.only else [])])
    else:
        pi_measure(args, 'smoke' if args.stage == 'pi-smoke' else 'measure')


if __name__ == '__main__':
    main()
