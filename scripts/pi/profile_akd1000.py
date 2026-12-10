#!/usr/bin/env python3
"""Profile where AKD1000 inference time goes. Run on the Raspberry Pi with the chip installed.

For one Pi bundle (a folder with checkpoint/ and workload/neural_inputs.npz, as uploaded by
scripts/pi/pi_experiments.py), this measures, without changing any model:

* each component's time in the deployed per-window pipeline, and the same call repeated
  without switching components, whose difference is the cost of reprogramming the chip;
* per-sentence batching: every component processes all of a sentence's windows in one call,
  with the outputs compared against the per-window pipeline;
* co-residence: whether the video encoder and head stay programmed together when alternated;
* a merged program: the video encoder and head combined into one Akida model, when both run
  on the chip and the encoder's output step equals the head's input step.

    python scripts/pi/profile_akd1000.py profile --bundle JOB_DIR --output profile.json
    python scripts/pi/profile_akd1000.py summarize profile_*.json

`summarize` runs anywhere and prints the figures reported in the paper, including a linear fit
of reprogramming time against program size over single-sequence components.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def median_ms(values):
    return round(1000 * statistics.median(values), 3)


def timed(function, repeats):
    durations = []
    for index in range(repeats):
        started = time.perf_counter()
        function(index)
        durations.append(time.perf_counter() - started)
    return median_ms(durations)


def recordings(bundle):
    """Per recording: frames (windows, h, w, n) and spectrograms (windows, h, w, 1) or None."""
    import numpy as np
    data = np.load(Path(bundle) / 'workload/neural_inputs.npz')
    result = []
    for key in sorted(k for k in data.files if k.startswith('video_')):
        video, audio = data[key], data['audio_' + key.split('_', 1)[1]]
        result.append((video[0], audio[0] if audio.ndim > 2 else None))
    return result


def component_profile(model, snn, windows):
    """Pipeline time per component, and each component repeated without switching."""
    log = {name: [] for name in snn}
    captured = {name: None for name in snn}
    original = {name: component.predict for name, component in snn.items()}

    def wrap(name):
        def predict(values):
            started = time.perf_counter()
            result = original[name](values)
            log[name].append(time.perf_counter() - started)
            if captured[name] is None:
                captured[name] = values
            return result
        return predict

    for name, component in snn.items():
        component.predict = wrap(name)
    try:
        for index in range(10):
            model.predict_preprocessed(*windows[index % len(windows)])
        for values in log.values():
            values.clear()
        pipeline = timed(lambda i: model.predict_preprocessed(*windows[i % len(windows)]), 80)
    finally:
        for name, component in snn.items():
            component.predict = original[name]
    result = {'pipeline_ms': pipeline, 'components': {}}
    for name, component in snn.items():
        values = captured[name]
        component.predict(values)
        repeat = timed(lambda i: component.predict(values), 40)
        result['components'][name] = {
            'in_pipeline_ms': median_ms(log[name]), 'repeat_ms': repeat,
            'sequences': len(component.sequences),
            'program_bytes': [len(s.program) if s.program is not None else 0 for s in component.sequences]}
    return result


def batching_profile(model, sentences):
    """Per-window pipeline against one call per component per sentence, with an output check."""
    import numpy as np
    identical, worst, windows = 0, 0.0, 0
    for frames, spec in sentences:
        separate = np.concatenate([np.asarray(model.predict_preprocessed(
            frames[w], None if spec is None else spec[w])).reshape(1, -1) for w in range(len(frames))])
        batched = np.asarray(model.predict_preprocessed_batch(frames, spec))
        identical += int(np.array_equal(separate, batched))
        worst = max(worst, float(np.abs(separate - batched).max()))
        windows += len(frames)
    def one_window_at_a_time(index):
        frames, spec = sentences[index % len(sentences)]
        for w in range(len(frames)):
            model.predict_preprocessed(frames[w], None if spec is None else spec[w])
    per_window = timed(one_window_at_a_time, 24)
    batched = timed(lambda i: model.predict_preprocessed_batch(*sentences[i % len(sentences)]), 24)
    mean_windows = windows / len(sentences)
    return {'recordings': len(sentences), 'windows': windows, 'identical_recordings': identical,
            'max_abs_diff': worst, 'per_window_ms_per_window': round(per_window / mean_windows, 3),
            'batched_ms_per_window': round(batched / mean_windows, 3),
            'note': 'Times are medians over recordings divided by the mean window count.'}


def batched_image_encoder(model, sentences):
    """Image encoder time per window when a whole sentence's frames go in one call."""
    import numpy as np
    durations, windows = [], 0
    for frames, _ in sentences * 2:
        count = frames.shape[-1]
        values = np.moveaxis(np.asarray(frames, dtype=np.float32), -1, 1).reshape(-1, *frames.shape[1:3], 1)
        started = time.perf_counter()
        model.image_encoder.predict(values)
        durations.append(time.perf_counter() - started)
        windows += len(values) // count
    return round(1000 * sum(durations) / windows, 3)


def video_head_features(model, frames):
    """Input of the video encoder for one window, exactly as the pipeline computes it."""
    import einops
    import numpy as np
    features = np.asarray(model.image_encoder.predict(
        np.asarray(einops.rearrange(frames, 'h w n -> n h w 1'), dtype=np.float32)))
    return features.reshape(1, features.shape[0], 1, -1)


def coresidence_profile(model, frames):
    video, head = model.video_encoder, model.predictor
    video_in = video_head_features(model, frames)
    head_in = video.predict(video_in).reshape(1, -1)
    for _ in range(5):
        head.predict(video.predict(video_in).reshape(1, -1))
    return {'video_repeat_ms': timed(lambda i: video.predict(video_in), 40),
            'head_repeat_ms': timed(lambda i: head.predict(head_in), 40),
            'alternating_ms': timed(lambda i: head.predict(video.predict(video_in).reshape(1, -1)), 40)}


def merged_profile(model, windows):
    """Combine the converted video encoder and head into one Akida program."""
    import akida
    import numpy as np
    from utils.akida_component_units import encode_features
    video, head = model.video_encoder, model.predictor
    if not np.isclose(video.output_step, head.input_unit, rtol=1e-7, atol=0):
        return {'skipped': 'video output step differs from head input step'}
    video_dict, head_dict = video.model.to_dict(), head.model.to_dict()
    head_layers = head_dict['layers'][1:]  # drop the head's own input layer
    head_layers[0]['inbounds'] = [video_dict['layers'][-1]['name']]
    merged = akida.Model.from_dict(dict(video_dict, layers=video_dict['layers'] + head_layers))
    device = akida.devices()[0]
    constraints = akida.MapConstraints(device)
    constraints.cnp_max_filters = 504  # as RealUnitSNN.map does for temporal encoders
    merged.map(device, mode=akida.MapMode.Minimal, constraints=constraints)

    def forward(frames):
        values = encode_features(video_head_features(model, frames), video.input_unit, video.input_maximum)
        if video.transpose:
            values = values.swapaxes(1, 2).copy()
        return np.asarray(merged.predict(values)).reshape(1, -1)
    identical, worst = 0, 0.0
    for frames, _ in windows:
        separate = np.asarray(model.predict_preprocessed(frames, None)).reshape(1, -1)
        joined = forward(frames)
        identical += int(np.array_equal(separate, joined))
        worst = max(worst, float(np.abs(separate - joined).max()))
    for index in range(5):
        model.predict_preprocessed(*windows[index]); forward(windows[index][0])
    return {'sequences': len(merged.sequences), 'windows': len(windows), 'identical_windows': identical,
            'max_abs_diff': worst,
            'pipeline_separate_ms': timed(lambda i: model.predict_preprocessed(*windows[i % len(windows)]), 60),
            'pipeline_merged_ms': timed(lambda i: forward(windows[i % len(windows)][0]), 60)}


def profile(bundle):
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    import akida
    from utils.akida_component_units import RealUnitSNN
    from utils.inference_backends import ComponentRunner
    model = ComponentRunner(str(Path(bundle) / 'checkpoint'), mode='akida').model
    components = {'image': model.image_encoder, 'video': model.video_encoder,
                  'spec': model.spec_encoder, 'head': model.predictor}
    snn = {name: c for name, c in components.items() if isinstance(c, RealUnitSNN)}
    sentences = recordings(bundle)
    windows = [(frames[w], None if spec is None else spec[w]) for frames, spec in sentences for w in range(len(frames))]
    result = {'bundle': Path(bundle).name, 'akida_version': akida.__version__,
              'neural_processors': len(getattr(akida.devices()[0].mesh, 'nps', [])) or None,
              'head_on_chip': 'head' in snn, 'per_window': component_profile(model, snn, windows),
              'batching': batching_profile(model, sentences)}
    result['batching']['image_encoder_ms_per_window'] = batched_image_encoder(model, sentences)
    if 'video' in snn and 'head' in snn and model.spec_encoder is None:
        result['coresidence'] = coresidence_profile(model, windows[0][0])
        result['merged_video_head'] = merged_profile(model, windows)
    return result


def summarize(paths):
    """The paper's figures: reprogramming fit, switching share and the GRID split-encoder cost."""
    import numpy as np
    profiles = [json.loads(Path(path).read_text()) for path in paths]
    sizes, costs, rows = [], [], {}
    for p in profiles:
        components = p['per_window']['components']
        switching = 0.0
        for name, c in components.items():
            if c['sequences'] == 1:
                sizes.append(c['program_bytes'][0] / 1024)
                costs.append(c['in_pipeline_ms'] - c['repeat_ms'])
                switching += c['in_pipeline_ms'] - c['repeat_ms']
        rows[p['bundle']] = {
            'pipeline_ms': p['per_window']['pipeline_ms'],
            'switching_share_single_sequence': round(switching / p['per_window']['pipeline_ms'], 3),
            'repeat_ms': {n: c['repeat_ms'] for n, c in components.items()},
            'multi_sequence_image_encoder_ms': (components['image']['repeat_ms']
                                                if components['image']['sequences'] > 1 else None),
            'batched_image_encoder_ms_per_window': p['batching']['image_encoder_ms_per_window'],
            'batching': {k: p['batching'][k] for k in ('identical_recordings', 'recordings', 'max_abs_diff',
                                                         'per_window_ms_per_window', 'batched_ms_per_window')},
            **({'coresidence': p['coresidence'], 'merged_video_head': p['merged_video_head']}
               if 'coresidence' in p else {})}
    slope, intercept = np.polyfit(sizes, costs, 1)
    fit = {'components': len(sizes), 'intercept_ms': round(float(intercept), 2),
           'slope_us_per_kb': round(1000 * float(slope), 2),
           'r': round(float(np.corrcoef(sizes, costs)[0, 1]), 3),
           'note': 'Reprogramming time = time in pipeline - time repeated without switching; single-sequence components.'}
    return {'reprogramming_fit': fit, 'models': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('profile', help='Profile one bundle on the chip')
    run.add_argument('--bundle', required=True)
    run.add_argument('--output', required=True)
    summary = commands.add_parser('summarize', help='Combine profiles into the reported figures')
    summary.add_argument('profiles', nargs='+')
    summary.add_argument('--output')
    args = parser.parse_args()
    if args.command == 'profile':
        if Path(args.output).exists():
            raise SystemExit(f'Refusing to overwrite {args.output}')
        result = profile(args.bundle)
        Path(args.output).write_text(json.dumps(result, indent=1) + '\n')
    else:
        result = summarize(args.profiles)
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
