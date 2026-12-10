#!/usr/bin/env python3
"""Measure how scheduling changes whole-system power: per-sentence batching and a fixed window rate.

Reuses the prepared bundles of the paper's models and the usual protocol (5 min loaded idle,
30 s settling, 5 min inference). Results go to artifacts/benchmarks/pi_scheduling, separate from
the per-window sessions behind the paper's tables. Finished jobs are skipped, so rerun after a
meter freeze to resume.

    python scripts/pi/measure_scheduling.py                       # card installed
    python scripts/pi/measure_scheduling.py --only '(nc|mobilenet)_tflite__window' \
        --results-dir artifacts/benchmarks/pi_scheduling_no_card  # card removed
    python scripts/pi/measure_scheduling.py --summarize paper/access_latex/data/pi_scheduling.json
    python scripts/pi/measure_scheduling.py --forward             # each chip component's forward alone
    python scripts/pi/measure_scheduling.py --summarize-forward paper/access_latex/data/pi_forward.json

--summarize condenses both folders into the small file the paper's table and text are built from.
--summarize-forward estimates each model's chip-only forward energy per window from the --forward sessions.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.pi.pi_experiments import _test_model, ensure_pi_idle, open_meter, parse_args

ARTIFACTS = ROOT / 'artifacts'
RESULTS = ARTIFACTS / 'benchmarks/pi_scheduling'
REAL_UNITS = '__real_units_v1__20261102T164301Z_645dd4fa'
MODELS = {
    'navir_v': ('paper_navir_video_qat_s42_clean_components' + REAL_UNITS,
                'paper_navir_video_s42_clean_tflite_neural',
                'ann_competitor_navir_overlap_video_s42_clean_neural'),
    'navir_av': ('paper_navir_noisy_audio_video_qat_s42_snr-10_components' + REAL_UNITS,
                 'paper_navir_noisy_audio_video_s42_snr-10_tflite_neural',
                 'ann_competitor_navir_overlap_av_s42_snr-10_neural'),
    'grid_v': ('paper_grid_unseen_e100_video_qat_s42_clean_components',
               'paper_grid_unseen_video_s42_clean_tflite_neural',
               'ann_competitor_grid_unseen_video_s42_clean_neural'),
    'grid_av': ('paper_grid_unseen_e100_noisy_audio_video_qat_s42_snr-10_components',
                'paper_grid_unseen_e100_noisy_audio_video_s42_snr-10_tflite_neural',
                'ann_competitor_grid_unseen_av_s42_snr-10_neural'),
}
# (bundle index in MODELS, backend, scope, paced). Paced sessions hold --rate windows per second.
CORE = [(0, 'akida', 'sentence', False), (0, 'akida', 'sentence', True), (0, 'akida', 'window', True),
        (1, 'int8', 'window', True), (1, 'int8', 'sentence', True)]
# Chip components of each model; AV heads run on the CPU and are not measured here.
FORWARD_COMPONENTS = {'navir_v': ('image', 'video', 'head'), 'navir_av': ('image', 'video', 'spec'),
                      'grid_v': ('image', 'video', 'head'), 'grid_av': ('image', 'video', 'spec')}
FORWARD_RESULTS = ARTIFACTS / 'benchmarks/pi_forward'
COMPARISON = [(2, 'int8', 'window', True), (2, 'int8', 'sentence', True),
              (0, 'host-snn', 'window', True), (0, 'host-snn', 'sentence', True)]


def forward_jobs(models=MODELS):
    """One unpaced session per chip component, repeating only that component's forward call."""
    return [(f'{model}__akida__forward_{component}', model, models[model][0], 'akida', 'window', None, component)
            for model in models for component in FORWARD_COMPONENTS[model]]


def job_name(model, bundle, backend, scope, rate):
    runtime = {0: backend, 1: 'nc_tflite', 2: 'mobilenet_tflite'}[bundle]
    return f'{model}__{runtime}__{scope}__{"free" if rate is None else f"{rate:g}wps"}'


def jobs(rate, models=MODELS, stages=(CORE, COMPARISON)):
    """Every core session first, then the comparison baselines."""
    return [(job_name(model, bundle, backend, scope, rate if paced else None), model, models[model][bundle], backend, scope,
             rate if paced else None, None)
            for stage in stages for model in models for bundle, backend, scope, paced in stage]


def summarize(folder):
    """One row per completed session: power, energy per window and pacing."""
    runtimes = {bundle: (model, runtime) for model, bundles in MODELS.items()
                for bundle, runtime in zip(bundles, ('component', 'nc_tflite', 'mobilenet_tflite'))}
    rows = []
    for path in sorted(Path(folder).glob('*.meter.json')):
        session = json.loads(path.read_text())
        if session.get('state') != 'completed':
            continue
        benchmark = json.loads(path.with_name(path.name.replace('.meter.json', '.json')).read_text())
        metadata, idle, active = session['metadata'], session['idle'], session['inference']
        model, runtime = runtimes[metadata['trial'].rsplit('__', 5)[0]]
        windows_per_call = benchmark['measured_windows'] / benchmark['measured_iterations']
        windows = active['completed_invocations'] * windows_per_call
        seconds = active['duration_seconds']
        rows.append({
            'model': model, 'runtime': metadata['backend'] if runtime == 'component' else runtime,
            'scope': metadata['scope'], 'target_windows_per_second': metadata.get('target_windows_per_second'),
            'idle_w': round(idle['mean_power_watts'], 4), 'active_w': round(active['mean_power_watts'], 4),
            'windows_per_second': round(windows / seconds, 3),
            'total_mwh_per_window': round(active['measured_mwh'] / windows, 6),
            'incremental_mwh_per_window': round((active['mean_power_watts'] - idle['mean_power_watts'])
                                                * seconds / 3.6 / windows, 6),
            'latency_ms_per_window': round(benchmark['latency_ms_mean'] / windows_per_call, 3),
            'missed_deadlines': benchmark.get('missed_deadlines'), 'session': path.name})
    keys = [(r['model'], r['runtime'], r['scope'], r['target_windows_per_second']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f'{folder} holds two sessions of one configuration; keep one')
    return rows


def _session(path):
    session = json.loads(path.read_text())
    if session.get('state') != 'completed':
        return None
    return session, json.loads(path.with_name(path.name.replace('.meter.json', '.json')).read_text())


def host_core_watts(folder=ARTIFACTS / 'benchmarks/pi'):
    """Whole-system power above idle of one busy core: the single-thread NC TFLite INT8 sessions."""
    watts = []
    for model in MODELS.values():
        for path in sorted(Path(folder).glob(f'{model[1]}__int8__window__t1__*.meter.json')):
            if (loaded := _session(path)) is not None:
                watts.append(loaded[0]['inference']['mean_power_watts'] - loaded[0]['idle']['mean_power_watts'])
    if not watts:
        raise ValueError(f'No single-thread NC TFLite INT8 sessions in {folder}')
    return min(watts), max(watts)


def summarize_forward(folder=FORWARD_RESULTS, core_watts=None):
    """Chip forward energy per window, summed over each model's chip components.

    The upper bound charges all system energy above idle to the chip. The estimate removes the host's
    share, its process CPU time charged at the power of one busy core (a range).
    """
    low_watts, high_watts = core_watts or host_core_watts()
    components = {model: {} for model in MODELS}
    for path in sorted(Path(folder).glob('*.meter.json')):
        if (loaded := _session(path)) is None:
            continue
        session, benchmark = loaded
        metadata, idle, active = session['metadata'], session['idle'], session['inference']
        model = next(name for name, bundles in MODELS.items() if metadata['trial'].rsplit('__', 5)[0] == bundles[0])
        calls, seconds = active['completed_invocations'], active['duration_seconds']
        upper = (active['mean_power_watts'] - idle['mean_power_watts']) * seconds / calls * 1e3
        host = benchmark['process_cpu_seconds'] / benchmark['measured_iterations'] * 1e3
        components[model][metadata['component_only']] = {
            'ms_per_call': round(seconds / calls * 1e3, 3), 'host_busy_fraction': round(host / (seconds / calls * 1e3), 3),
            'idle_w': round(idle['mean_power_watts'], 4), 'active_w': round(active['mean_power_watts'], 4),
            'upper_mj': round(upper, 3), 'chip_mj': [round(upper - host * high_watts, 3), round(upper - host * low_watts, 3)],
            'session': path.name}
    models = {}
    for model, parts in components.items():
        if sorted(parts) != sorted(FORWARD_COMPONENTS[model]):
            raise ValueError(f'{model} lacks forward sessions for {set(FORWARD_COMPONENTS[model]) - set(parts)}')
        total = lambda key, index=None: sum(p[key] if index is None else p[key][index] for p in parts.values())
        models[model] = {'ms_per_window': round(total('ms_per_call'), 3),
                         'upper_mwh_per_window': round(total('upper_mj') / 3600, 5),
                         'chip_mwh_per_window': [round(total('chip_mj', 0) / 3600, 5), round(total('chip_mj', 1) / 3600, 5)],
                         'components': parts}
    return {'host_core_watts': [round(low_watts, 3), round(high_watts, 3)], 'models': models,
            'note': 'Written by scripts/pi/measure_scheduling.py --summarize-forward. AV models exclude the CPU head.'}


def command(label, backend, scope, rate, args, results=RESULTS, component=None):
    identity = json.loads((ARTIFACTS / 'pi/bundles' / label / 'bundle.json').read_text())
    result = ['test', '--host', args.host, '--meter-host', args.meter_host, '--artifacts', str(ARTIFACTS),
              '--results-dir', str(results), '--model', re.sub(r'__real_units.*$', '', label),
              '--recipe', str(ARTIFACTS / 'pi/bundles' / label / 'recipe.yaml'), '--checkpoint', identity['checkpoint'],
              '--label', label, '--prepare-backends', ' '.join(identity['backends']), '--backends', backend,
              '--scopes', scope, '--threads', '4', '--seed', str(identity['seed']), '--samples', str(identity['samples']),
              '--repeats', '1', '--seconds', '0', '--representative-batches', '100',
              '--warmup', '2' if args.smoke else '50', '--iterations', '3' if args.smoke else '1000']
    if identity['snr_db'] is not None:
        result += ['--snr-db', str(identity['snr_db'])]
    if rate is not None:
        result += ['--target-windows-per-second', str(rate)]
    if component is not None:
        result += ['--component-only', component]
    if not args.smoke:
        result += ['--fnb58-meter', '--meter-seconds', '300', '--meter-settling-seconds', '30']
        if args.meter_device:
            result += ['--meter-device', args.meter_device]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='raspberry')
    parser.add_argument('--meter-host', default='local')
    parser.add_argument('--meter-device')
    parser.add_argument('--rate', type=float, default=5.0, help='Windows per second of the paced sessions')
    parser.add_argument('--only', help='Regular expression selecting job names')
    parser.add_argument('--smoke', action='store_true', help='Three iterations of each job, no meter')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--forward', action='store_true',
                        help='Run the single-component forward sessions instead of the scheduling sessions')
    parser.add_argument('--results-dir', type=Path,
                        help='A separate folder per hardware setup, e.g. with the AKD1000 card removed')
    parser.add_argument('--summarize', type=Path, metavar='OUTPUT',
                        help='Write the summary of the card-installed and card-removed sessions and exit')
    parser.add_argument('--summarize-forward', type=Path, metavar='OUTPUT',
                        help='Write the chip-only forward energy estimate of the --forward sessions and exit')
    args = parser.parse_args()
    if args.summarize_forward:
        args.summarize_forward.write_text(json.dumps(summarize_forward(), indent=1) + '\n')
        print(f'Forward energy summarized in {args.summarize_forward}')
        return
    if args.summarize:
        summary = {'card_installed': summarize(RESULTS), 'card_removed': summarize(RESULTS.with_name(RESULTS.name + '_no_card')),
                   'note': 'Written by scripts/pi/measure_scheduling.py --summarize from the FNB58 sessions.'}
        args.summarize.write_text(json.dumps(summary, indent=1) + '\n')
        print(f'{len(summary["card_installed"])} + {len(summary["card_removed"])} sessions summarized in {args.summarize}')
        return
    results = (args.results_dir or (FORWARD_RESULTS if args.forward else RESULTS)).resolve()
    state_path = results / ('status_forward.json' if args.forward else f'status_{args.rate:g}wps.json')
    state = json.loads(state_path.read_text()) if state_path.exists() and not args.smoke else {}
    selected = [job for job in (forward_jobs() if args.forward else jobs(args.rate))
                if not args.only or re.search(args.only, job[0])]
    pending = [job for job in selected if args.smoke or state.get(job[0]) != 'completed']
    print(f'{len(pending)} of {len(selected)} jobs pending, about {len(pending) * 10.5 / 60:.1f} h.', flush=True)
    if args.list:
        print('\n'.join(job[0] for job in pending))
        return
    if not pending:
        return

    def run_queue(meter=None):
        for name, _, label, backend, scope, rate, component in pending:
            print('==>', name, flush=True)
            ensure_pi_idle(args.host)
            _test_model(parse_args(command(label, backend, scope, rate, args, results, component)), meter)
            if not args.smoke:
                state[name] = 'completed'
                state_path.write_text(json.dumps(state, indent=2) + '\n')

    results.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        run_queue()
        return
    first = pending[0]
    trace = results / f'meter-preflight-{time.strftime("%Y%m%dT%H%M%S")}.jsonl'
    try:
        # One continuous meter session: some FNB58 firmware wedges when reopened.
        with open_meter(parse_args(command(first[2], first[3], first[4], first[5], args, results, first[6])), trace) as meter:
            run_queue(meter)
    except RuntimeError as error:
        if not re.search('fnb58|meter', str(error), re.IGNORECASE):
            raise
        raise SystemExit(f'{error}\n\nThe power meter stopped responding. Power-cycle it, check that no benchmark is '
                         'still running on the Pi, and rerun this script to resume.') from error


if __name__ == '__main__':
    main()
