"""WER of a deployed Akida model through its real runtime (host software or AKD1000).

Runs the exact deployment path (utils.inference_backends.ComponentRunner ->
WordPredictorMMModel, freshly converting the QAT Keras components) over a test
split, one window at a time, and decodes with the paper's grammar decoder.

  --mode cpu    Akida software runtime on the host (no device needed).
  --mode akida  AKD1000 hardware (Pi only).

Inputs come from either
  --recipe/--condition   the same SentenceDataset pipeline and SNR noise seed as
                         scripts/evaluation/evaluate_runtime_variants.py (workstation), or
  --pack DIR             a saved inputs.npz pack (works on the Pi; no dataset).
--export-pack N writes the first N dataset recordings as such a pack, so the
identical inputs can be replayed on the Pi for a hardware/software parity check.
--reference-logits compares per-recording logits bit-for-bit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dataset_samples(args):
    """Yield (video, audio, labels) exactly as the Keras evaluator sees them."""
    import zarr
    from types import SimpleNamespace
    from dataset.dataset_sentence import SentenceDataset
    from utils import general_utils
    from utils.recipe_overrides import apply_recipe_overrides
    from scripts.evaluation.evaluate_runtime_variants import condition_params
    recipe = general_utils.yaml_to_dict(args.recipe)
    apply_recipe_overrides(recipe, args.override)
    general_utils.set_random_seed(args.seed)
    params = condition_params(recipe, SimpleNamespace(
        batch_size=1, max_samples=args.max_samples, condition=args.condition,
        snr_db=args.snr_db, seed=args.seed))
    vocabulary = list(zarr.open(params['zarr_data_path'], mode='r').attrs['vocabulary'])
    dataset = SentenceDataset(file_index='read', split='test', shuffle=False, **params).create_tf_dataset()

    def generator():
        for inputs, labels in dataset:
            video, audio = [value.numpy() for value in inputs]
            yield video, audio, labels.numpy()
    return vocabulary, generator(), params


def pack_samples(pack):
    import numpy as np
    metadata = json.loads((pack / 'metadata.json').read_text())
    if sha256(pack / 'inputs.npz') != metadata['cache_sha256']:
        raise ValueError('Input pack changed')

    def generator():
        with np.load(pack / 'inputs.npz', allow_pickle=False) as archive:
            for index in range(metadata['samples']):
                suffix = f'{index:06d}'
                yield tuple(archive[f'{k}_{suffix}'] for k in ('video', 'audio', 'labels'))
    return metadata['vocabulary'], generator(), metadata.get('data_params')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='QAT checkpoint directory with *_q.keras components')
    parser.add_argument('--mode', choices=('cpu', 'akida'), default='cpu')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--recipe')
    source.add_argument('--pack', type=Path)
    parser.add_argument('--condition', choices=('clean', 'snr'), default='clean')
    parser.add_argument('--snr-db', type=float)
    parser.add_argument('--override', action='append', default=[], metavar='KEY::PATH=VALUE')
    parser.add_argument('--grammar', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--export-pack', type=Path, help='Write the evaluated dataset inputs as a replayable pack')
    parser.add_argument('--reference-logits', type=Path, help='logits.npz from an earlier run to compare bit-for-bit')
    parser.add_argument('--output', type=Path, required=True, help='Output directory (must not exist)')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f'Refusing existing output {args.output}')
    if args.condition == 'snr' and args.snr_db is None:
        raise ValueError('--condition snr requires --snr-db')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import numpy as np
    from utils.inference_backends import ComponentRunner
    from utils.ctc_data import extract_logit_length, extract_reference_tokens
    from utils.ctc_decoders import CTCPrefixBeamDecoder, greedy_ctc_decode, load_grammar
    from utils.wer_metrics import word_error_statistics

    if args.pack:
        vocabulary, samples, data_params = pack_samples(args.pack)
    else:
        vocabulary, samples, data_params = dataset_samples(args)
    blank = vocabulary.index('sil')
    grammar = load_grammar(args.grammar, {w: i for i, w in enumerate(vocabulary)})
    decoders = {'greedy': lambda values: greedy_ctc_decode(values, blank),
                'grammar': CTCPrefixBeamDecoder(blank, 16, 12, grammar).decode}
    runner = ComponentRunner(args.checkpoint, mode=args.mode, cpu_backend='legacy')
    reference = np.load(args.reference_logits, allow_pickle=False) if args.reference_logits else None

    args.output.mkdir(parents=True)
    references, predictions, logits, exported = [], {k: [] for k in decoders}, {}, {}
    mismatches, compared, max_abs = 0, 0, 0.0
    started = time.time()
    for index, (video, audio, labels) in enumerate(samples):
        if args.max_samples is not None and index >= args.max_samples:
            break
        windows = extract_logit_length(labels[0], video.shape[1])
        values = np.concatenate([np.asarray(runner.model.predict_preprocessed(
            video[0, w] if video.ndim > 2 else None,
            audio[0, w] if audio.ndim > 2 else None)).reshape(1, -1) for w in range(windows)], axis=0)
        key = f'{index:06d}_scaled'
        logits[key] = values
        if args.export_pack:
            exported.update({f'video_{index:06d}': video, f'audio_{index:06d}': audio, f'labels_{index:06d}': labels})
        if reference is not None and key in reference.files:
            compared += 1
            expected = reference[key]
            if expected.shape != values.shape or not np.array_equal(expected, values):
                mismatches += 1
                if expected.shape == values.shape:
                    max_abs = max(max_abs, float(np.abs(expected.astype(np.float64) - values).max()))
        references.append(' '.join(vocabulary[int(t)] for t in extract_reference_tokens(labels[0])))
        for name, decode in decoders.items():
            predictions[name].append(' '.join(vocabulary[t] for t in decode(values).tokens))
        if (index + 1) % 50 == 0:
            print(f'{index + 1} recordings, {time.time() - started:.0f} s', flush=True)

    metrics = {name: word_error_statistics(references, preds) for name, preds in predictions.items()}
    if data_params and 'NAVIR_data' in str(data_params.get('zarr_data_path', '')):
        from utils.command_inference import infer_triplet
        for name, preds in predictions.items():
            metrics[name]['command_accuracy'] = float(np.mean([infer_triplet(a) == infer_triplet(b)
                                                               for a, b in zip(references, preds)]))
    np.savez_compressed(args.output / 'logits.npz', **logits)
    (args.output / 'predictions.json').write_text(json.dumps(
        {'references': references, 'predictions': predictions}, indent=2) + '\n')
    if args.export_pack:
        args.export_pack.mkdir(parents=True)
        np.savez(args.export_pack / 'inputs.npz', **exported)
        shutil_grammar = Path(args.grammar).read_bytes()
        (args.export_pack / 'grammar.txt').write_bytes(shutil_grammar)
        (args.export_pack / 'metadata.json').write_text(json.dumps({
            'schema': 1, 'samples': len(references), 'scope': 'test_prefix', 'vocabulary': vocabulary,
            'data_params': data_params, 'condition': args.condition, 'snr_db': args.snr_db,
            'cache_sha256': sha256(args.export_pack / 'inputs.npz')}, indent=2, default=str) + '\n')
    report = {
        'schema': 1, 'runtime': f'akida_{"software_host" if args.mode == "cpu" else "hardware"}',
        'backend': runner.backend, 'component_contract': runner.component_contract,
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_hashes': {p.name: sha256(p) for p in sorted(Path(args.checkpoint).glob('*.keras'))},
        'inputs': str(args.pack) if args.pack else 'dataset',
        'condition': args.condition, 'snr_db': args.snr_db if args.condition == 'snr' else None,
        'samples': len(references),
        'evaluation_scope': 'full_test_split' if args.max_samples is None else 'test_prefix',
        'decoders': {name: {'wer': m['corpus_wer'], 'mean_utterance_wer': m['mean_utterance_wer'],
                            'sentence_accuracy': float(np.mean([a == b for a, b in zip(references, predictions[name])])),
                            **({'command_accuracy': m['command_accuracy']} if 'command_accuracy' in m else {})}
                     for name, m in metrics.items()},
        'reference_logits': None if reference is None else {
            'path': str(args.reference_logits), 'compared_recordings': compared,
            'bit_exact_recordings': compared - mismatches, 'max_abs_difference': max_abs},
        'elapsed_seconds': time.time() - started, 'script_sha256': sha256(__file__)}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('backend', 'samples', 'decoders', 'reference_logits')}, indent=2))


if __name__ == '__main__':
    main()
