"""Full-split WER with every Akida encoder running on the AKD1000.

The Akida software runtime is not a safe proxy for the chip: on some checkpoints
an encoder differs repeatably between software and hardware. WER of a deployed
model therefore has to be measured on the device. Running the complete pipeline
over a full test split is slow, so this script exploits two facts:

  * Video inputs do not depend on SNR, so a model's video features are measured
    once and reused for every noise condition.
  * The spec encoder runs alone at a few ms per window.

The predictor runs where it runs in deployment: Keras QAT on the Pi CPU for the
hybrid AV models, otherwise on the AKD1000. No dataset is needed on the Pi.

  export    Workstation: write uint8 sensor inputs as chunks (no model needed).
  hardware  Upload and run on the Pi. Finished chunks are kept, and a crashed
            worker is restarted, so an interrupted run resumes.
  decode    Workstation: decoders, WER, comparison with the software runtime.
  all       The three steps in order.
  pi-worker Internal: what `hardware` runs on the Pi.

Run through `make evaluate-chip`. About 3 h and 7 GB of local disk for all models.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARTIFACTS = Path(os.environ.get('NAVIR_ARTIFACTS', ROOT / 'artifacts')).resolve()
CONVERTED = ARTIFACTS / 'evaluation/generated/converted'
WORK = ARTIFACTS / 'benchmarks/pi/akd1000-wer'
SNR = {'clean': None, 'snr0': 0.0, 'snr-5': -5.0, 'snr-10': -10.0, 'snr-15': -15.0}
CHUNK = 4000  # windows per file; also the unit of resuming after a crash


def models(args):
    from scripts.experiments import chip_models
    return chip_models(args.seed, args.only)


def work_dir(args, name):
    return WORK / (f'prefix{args.max_samples}' if args.max_samples else 'full') / name


def sensor_codes(values, pattern):
    """The uint8 codes RealUnitSNN.predict derives from a float sensor input."""
    import einops
    import numpy as np
    values = np.asarray(einops.rearrange(values, pattern), dtype=np.float32)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 255):
        raise ValueError('Sensor input is outside finite uint8 range')
    return values.astype(np.uint8)


def export(args):
    from types import SimpleNamespace
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import numpy as np
    from utils.ctc_data import extract_logit_length, extract_reference_tokens
    from scripts.evaluation.evaluate_converted_model import dataset_samples
    for name, config in models(args).items():
        pack = work_dir(args, name) / 'pack'
        pack.mkdir(parents=True, exist_ok=True)
        # Frames come from the first condition; both are noise-independent per model.
        for position, condition in enumerate(config['conditions'] if config['audio'] else ['clean']):
            done = pack / f'{condition}.done.json'
            if done.exists():
                print(f'{name} {condition}: already exported', flush=True)
                continue
            started = time.time()
            vocabulary, samples, _ = dataset_samples(SimpleNamespace(
                recipe=str(config['recipe']), override=[], seed=42, max_samples=args.max_samples,
                condition='clean' if condition == 'clean' else 'snr', snr_db=SNR[condition]))
            frames, specs, counts, references, chunk_f, chunk_s = [], [], [], [], 0, 0

            def flush(final=False):
                nonlocal frames, specs, chunk_f, chunk_s
                if position == 0 and (len(frames) >= CHUNK or (final and frames)):
                    np.save(pack / f'frames_{chunk_f:04d}.npy', np.stack(frames))
                    frames, chunk_f = [], chunk_f + 1
                if config['audio'] and (len(specs) >= CHUNK or (final and specs)):
                    np.save(pack / f'spec_{condition}_{chunk_s:04d}.npy', np.concatenate(specs))
                    specs, chunk_s = [], chunk_s + 1

            for index, (video, audio, labels) in enumerate(samples):
                if args.max_samples is not None and index >= args.max_samples:
                    break
                windows = extract_logit_length(labels[0], video.shape[1])
                counts.append(int(windows))
                references.append(' '.join(vocabulary[int(t)] for t in extract_reference_tokens(labels[0])))
                for window in range(windows):
                    if position == 0:
                        frames.append(sensor_codes(video[0, window], 'h w n -> n h w 1'))
                    if config['audio']:
                        specs.append(sensor_codes(audio[0, window], 'h w 1 -> 1 h w 1'))
                    flush()
            flush(final=True)
            done.write_text(json.dumps({'counts': counts, 'references': references, 'vocabulary': vocabulary}))
            print(f'{name} {condition}: {sum(counts)} windows, {time.time() - started:.0f} s', flush=True)


def save_atomic(path, array):
    import numpy as np
    temporary = path.with_suffix('.tmp.npy')
    np.save(temporary, array)
    temporary.replace(path)


def pi_worker(args):
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import numpy as np
    from utils.akida_component_units import RealUnitSNN
    from utils.inference_backends import ComponentRunner
    pack, results = Path(args.pack), Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    model = ComponentRunner(args.checkpoint, mode='akida', cpu_backend='legacy').model
    if model.video_encoder is None:
        raise ValueError('Expected a temporal video encoder')

    # Same branch as WordPredictorMMModel.predict_preprocessed, with its outputs kept.
    def video_features(frames):
        image = np.asarray(model._run_model(model.image_encoder, frames))
        video = image.reshape(1, image.shape[0], 1, -1)
        if tuple(model.video_encoder.source_input_shape[1:3])[0] == 1:
            video = video.swapaxes(1, 2).copy()
        return model._flatten_features(model._run_model(model.video_encoder, video))

    def measure(prefix, encoder):
        parts = []
        for source in sorted(pack.glob(f'{prefix}_[0-9][0-9][0-9][0-9].npy')):
            output = results / f'features_{source.name}'
            if not output.exists():
                started, inputs = time.time(), np.load(source)
                values = np.stack([encoder(inputs[index]) for index in range(len(inputs))])
                save_atomic(output, values)
                print(f'{source.stem}: {len(inputs)} windows, {(time.time() - started) / len(inputs) * 1000:.1f} ms each',
                      flush=True)
            parts.append(np.load(output))
        return np.concatenate(parts)

    video = measure('frames', video_features)
    for condition in args.conditions:
        output = results / f'logits_{condition}.npy'
        if output.exists():
            continue
        features = video
        if model.spec_encoder is not None:
            spec = measure(f'spec_{condition}', lambda values: model._flatten_features(
                model._run_model(model.spec_encoder, values[None])))
            if len(spec) != len(video):
                raise ValueError(f'{condition}: spec and video windows differ')
            features = np.concatenate([video, spec], axis=-1)
        if isinstance(model.predictor, RealUnitSNN):
            logits = np.stack([np.asarray(model._run_model(model.predictor, features[i:i + 1])).reshape(-1)
                               for i in range(len(features))])
        else:
            logits = np.concatenate([np.asarray(model.predictor(features[i:i + 1024], training=False))
                                     for i in range(0, len(features), 1024)]).reshape(len(features), -1)
        save_atomic(output, logits)
        print(f'{condition}: logits for {len(logits)} windows', flush=True)
    (results / 'runtime.json').write_text(json.dumps({
        'backend': ComponentRunner.__name__, 'contract': model.component_contract}, default=str) + '\n')


def hardware(args):
    from types import SimpleNamespace
    from scripts.pi.pi_experiments import ensure_pi_idle, remote, source_release, upload, workspace
    
    pi = SimpleNamespace(host=args.host, directory='navir_pi_v2', artifacts=str(ARTIFACTS))
    root = workspace(pi)
    state = json.loads(remote(pi, "from pathlib import Path; import sys; "
                                  "print((Path(sys.argv[1])/'environment.json').read_text())", root))
    source = source_release(pi, root)  # environment.json's own 'source' can be stale
    for name, config in models(args).items():
        work = work_dir(args, name)
        tag = f'akd_wer_{work.parent.name}_{name}'
        ensure_pi_idle(args.host)
        bundle = ARTIFACTS / 'pi/bundles' / config['bundle']
        if not bundle.is_dir():
            raise FileNotFoundError(f'{bundle} is missing; run make export first')
        upload(pi, root, bundle, 'jobs', config['bundle'])  # Skipped when already on the Pi.
        subprocess.run(['rsync', '-a', '--partial', f'{work / "pack"}/', f'{args.host}:{root}/jobs/{tag}/'], check=True)
        results = f'{root}/results/{tag}'
        command = ['env', 'CUDA_VISIBLE_DEVICES=', state['python'], f'{source}/scripts/evaluation/evaluate_on_akd1000.py',
                   'pi-worker', '--pack', f'{root}/jobs/{tag}', '--results', results,
                   '--checkpoint', f'{root}/jobs/{config["bundle"]}/checkpoint', '--conditions', *config['conditions']]
        for attempt in range(1, args.attempts + 1):
            print(f'== {name}: Pi worker, attempt {attempt}', flush=True)
            completed = subprocess.run(
                ['ssh', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30', args.host,
                 f'cd {shlex.quote(source)} && {shlex.join(command)} 2>&1 | grep -E --line-buffered '
                 + "'windows|logits|Error|Traceback'; exit ${PIPESTATUS[0]}"])
            if completed.returncode == 0:
                break
            print(f'{name}: worker failed with code {completed.returncode}', flush=True)
            if attempt == args.attempts:
                raise RuntimeError(f'{name}: worker failed {attempt} times; re-run the same command to resume')
            ensure_pi_idle(args.host)
        local = work / 'hardware'
        local.mkdir(parents=True, exist_ok=True)
        subprocess.run(['rsync', '-a', '--include=logits_*.npy', '--include=features_frames_*.npy',
                        '--include=runtime.json', '--exclude=*', f'{args.host}:{results}/', f'{local}/'], check=True)


def decode(args):
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import numpy as np
    from utils.ctc_decoders import CTCPrefixBeamDecoder, greedy_ctc_decode, load_grammar
    from utils.wer_metrics import word_error_statistics
    suffix = f'_prefix{args.max_samples}' if args.max_samples else ''
    for name, config in models(args).items():
        work = work_dir(args, name)
        for condition in config['conditions']:
            meta = json.loads((work / f'pack/{condition}.done.json').read_text())
            vocabulary, references, counts = meta['vocabulary'], meta['references'], meta['counts']
            blank = vocabulary.index('sil')
            grammar = load_grammar(str(config['grammar']), {word: i for i, word in enumerate(vocabulary)})
            decoders = {'greedy': lambda values: greedy_ctc_decode(values, blank),
                        'grammar': CTCPrefixBeamDecoder(blank, 16, 12, grammar).decode}
            windows = np.load(work / f'hardware/logits_{condition}.npy')
            if len(windows) != sum(counts):
                raise ValueError(f'{name} {condition}: {len(windows)} logits for {sum(counts)} windows')
            logits = np.split(windows, np.cumsum(counts)[:-1])
            predictions = {key: [' '.join(vocabulary[t] for t in decoder(values).tokens) for values in logits]
                           for key, decoder in decoders.items()}
            summaries = {}
            for key, values in predictions.items():
                statistics = word_error_statistics(references, values)
                summaries[key] = {
                    'wer': statistics['corpus_wer'], 'mean_utterance_wer': statistics['mean_utterance_wer'],
                    'sentence_accuracy': float(np.mean([a == b for a, b in zip(references, values)]))}
                if 'navir' in name:
                    from utils.command_inference import infer_triplet
                    summaries[key]['command_accuracy'] = float(np.mean(
                        [infer_triplet(a) == infer_triplet(b) for a, b in zip(references, values)]))
            report = {'schema': 1, 'runtime': 'akd1000_all_encoders', 'model': name,
                      'condition': condition, 'samples': len(references), 'windows': int(len(windows)),
                      'evaluation_scope': 'test_prefix' if args.max_samples else 'full_test_split',
                      'decoders': summaries}

            def against(path, label):
                with np.load(path) as reference:
                    differences = [np.abs(reference[f'{i:06d}_scaled'] - values).max(axis=1)
                                   for i, values in enumerate(logits) if f'{i:06d}_scaled' in reference.files]
                joined = np.concatenate(differences)
                report[label] = {'recordings': len(differences), 'max_abs_difference': float(joined.max()),
                                 'windows_above_1e-3': int((joined > 1e-3).sum()), 'windows': int(len(joined))}

            software = CONVERTED / name / condition / 'logits.npz'
            if software.exists():
                against(software, 'vs_akida_software')
            output = CONVERTED / name / f'{condition}{suffix}_akd1000'
            output.mkdir(parents=True, exist_ok=True)
            (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            (output / 'predictions.json').write_text(json.dumps(
                {'references': references, 'predictions': predictions}) + '\n')
            np.savez_compressed(output / 'logits.npz', **{f'{i:06d}_scaled': v for i, v in enumerate(logits)})
            print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('export', 'hardware', 'decode', 'all', 'pi-worker'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--only', help='Regular expression selecting models')
    parser.add_argument('--host', default='raspberry')
    parser.add_argument('--attempts', type=int, default=5)
    parser.add_argument('--pack')
    parser.add_argument('--results')
    parser.add_argument('--checkpoint')
    parser.add_argument('--conditions', nargs='+')
    args = parser.parse_args()
    if args.action == 'pi-worker':
        pi_worker(args)
        return
    if args.action in ('export', 'all'):
        export(args)
    if args.action in ('hardware', 'all'):
        hardware(args)
    if args.action in ('decode', 'all'):
        decode(args)


if __name__ == '__main__':
    main()
