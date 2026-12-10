import os
import argparse
import sys


def _requested_device_from_argv(argv):
    for index, argument in enumerate(argv):
        if argument == '--device' and index + 1 < len(argv):
            return argv[index + 1]
        if argument.startswith('--device='):
            return argument.split('=', 1)[1]
    return 'auto'


# Device visibility must be set before TensorFlow or cnn2snn is imported.
if _requested_device_from_argv(sys.argv[1:]) == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from cnn2snn import set_akida_version, AkidaVersion
import tensorflow as tf
import zarr
import hydra
from tqdm import tqdm
import tf_keras

script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), '..', '..'))
from dataset.dataset_sentence import SentenceDataset
from utils import general_utils
from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss
from utils.word_error_rate_callback import WERCallback
from utils.command_inference import infer_triplet
from utils.recipe_overrides import apply_recipe_overrides
from utils.wer_metrics import collapse_consecutive_duplicates, word_error_statistics
import models.efficient_avsr  # Registers conventional baseline layers.


def _is_navir_task(recipe):
    zarr_path = recipe['data_params'].get('zarr_data_path', '')
    return zarr_path.endswith('NAVIR_data.zarr') or 'NAVIR_data.zarr' in zarr_path


def _detect_dataset(recipe):
    zarr_path = recipe['data_params']['zarr_data_path']
    if 'GRID_data' in zarr_path:
        return 'GRID'
    if zarr_path.endswith('NAVIR_data.zarr'):
        return 'NAVIR'
    raise ValueError('Unknown dataset in recipe data_params zarr_data_path')


def _apply_evaluation_overrides(recipe, seed=42):
    data_params = recipe['data_params']
    data_params['noise_seed'] = seed
    data_params['num_parallel_calls'] = 1
    data_params['audio_memory_cache_samples'] = 0
    data_params['video_memory_cache_samples'] = 0
    data_params['noise_memory_cache_clips'] = 0
    data_params['audio_memory_cache_fraction'] = 0.0
    data_params['video_memory_cache_fraction'] = 0.0
    data_params['noise_memory_cache_fraction'] = 0.0


def _results_filename_with_wer(results_filename, corpus_wer):
    from pathlib import Path

    path = Path(results_filename)
    percentage = f'{corpus_wer * 100:.2f}'.replace('.', '_')
    return str(path.with_name(f'{path.stem}_{percentage}{path.suffix}'))


def _configure_execution_device(device):
    """Validate and report the backend selected before TensorFlow import."""
    gpus = tf.config.list_physical_devices('GPU')
    if device == 'cpu':
        if gpus:
            raise RuntimeError('CPU selection was applied after TensorFlow initialized')
        print('Using TensorFlow CPU for evaluation')
        return

    if device == 'gpu' and not gpus:
        raise RuntimeError('--device gpu requested, but TensorFlow detected no GPU')

    if gpus:
        print(f'Using TensorFlow GPU for evaluation: {gpus[0].name}')
    else:
        print('No TensorFlow GPU detected; using CPU for evaluation')


def _resolve_grammar_path(dataset_name, cli_path=None, config_path=None, repo_root=None):
    """Resolve a beam-search grammar without depending on the process cwd."""
    from pathlib import Path

    def existing(path, base=None):
        candidate = Path(path).expanduser()
        if not candidate.is_absolute() and base is not None:
            candidate = base / candidate
        candidate = candidate.resolve()
        return candidate if candidate.is_file() else None

    if cli_path:
        grammar = existing(cli_path)
        if grammar is None:
            raise FileNotFoundError(f'{dataset_name} grammar file not found: {cli_path}')
        return str(grammar)

    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    defaults = {
        'GRID': root / 'GRID_dataset' / 'parsed_command_words_GRID.txt',
        'NAVIR': root / 'NAVIR_dataset' / 'parsed_command_words_NAVIR.txt',
    }
    grammar = existing(defaults[dataset_name])
    if grammar is not None:
        return str(grammar)

    if config_path:
        import yaml

        config_file = Path(config_path).expanduser().resolve()
        with config_file.open('r') as stream:
            config = yaml.safe_load(stream) or {}
        grammar = existing(
            config.get(f'{dataset_name}_possible_sentences_file', ''),
            config_file.parent,
        )
        if grammar is not None:
            return str(grammar)

    raise FileNotFoundError(
        f'No {dataset_name} grammar found; pass --{dataset_name.lower()}-grammar '
        'or provide a repository default.'
    )


@set_akida_version(AkidaVersion.v1)
def main(args):
    _configure_execution_device(args.device)

    if args.recipe is None:
        potential_recipe_path = os.path.join(args.checkpoint, '..', '..', 'recipe.yaml')
        if os.path.exists(potential_recipe_path):
            print(f'Found recipe at {potential_recipe_path}, using it for testing')
            args.recipe = potential_recipe_path
        else:
            raise ValueError('No recipe provided and no recipe found in checkpoint directory')

    recipe = general_utils.yaml_to_dict(args.recipe)
    apply_recipe_overrides(recipe, args.override)
    general_utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    _apply_evaluation_overrides(recipe)

    if args.noise_aug_ratio is not None:
        recipe['data_params']['noise_aug_ratio'] = args.noise_aug_ratio
    if args.snr_db is not None:
        recipe['data_params']['audio_snr_db'] = args.snr_db
    if args.snr_db is not None or args.noise_aug_ratio is not None:
        if recipe['data_params'].get('urbansound_test_fold', None) is None:
            recipe['data_params']['urbansound_test_fold'] = 1
            print(f'No urbansound_test_fold specified in recipe, defaulting to fold 1 for noise augmentation during testing')

    dataset_class = SentenceDataset(
        file_index='read' if not args.index_data else 'write',
        split='test',
        shuffle=False,
        **recipe['data_params'],
    )

    dataset = dataset_class.create_tf_dataset()

    label_type = recipe['data_params'].get('label_type', 'word')
    if label_type != 'word':
        raise ValueError('Only word-level SentenceDataset recipes are supported.')
    zarr_dataset = zarr.open(recipe['data_params']['zarr_data_path'], mode='r')

    word_to_idx = {word: i for i, word in enumerate(zarr_dataset.attrs['vocabulary'])}
    blank_index = word_to_idx['sil']
    vocab_size = len(zarr_dataset.attrs['vocabulary'])

    prefix = ''
    if args.noise_aug_ratio is not None:
        prefix += f'_nr_{args.noise_aug_ratio}_'.replace('.', '')
    if args.snr_db is not None:
        prefix += f'_snr_{args.snr_db}_'.replace('.', '')

    if args.eval_method == 'beam':
        prefix += '_beam'
    elif args.eval_method == 'naive':
        prefix += '_naive'

    print(f'Testing checkpoint: {args.checkpoint}')

    def _instantiate_model_from_recipe():
        if 'model' not in recipe:
            raise ValueError('Recipe does not contain a model section required to rebuild a quantized checkpoint.')

        return hydra.utils.instantiate(
            recipe['model'],
            vocab_size=vocab_size,
            n_frames=recipe['data_params']['video_window_size'],
            _recursive_=False,
        )

    has_quantized_artifacts = (
        os.path.isdir(args.checkpoint)
        and os.path.exists(os.path.join(args.checkpoint, 'predictor_q.keras'))
    )

    if args.use_quantized_model or args.use_snn:
        # Rebuild from recipe to avoid model.keras deserialization mismatches
        # between evolving subclassed-model graphs and archived weights.
        model = _instantiate_model_from_recipe()
        model.load_quantized_model(args.checkpoint)

        if not args.use_snn:
            print('Using quantized Akida model for testing')
            results_filename = args.checkpoint + prefix + '_q_results.txt'
        else:
            print("Converting quantized model to SNN...")
            model.convert2snn()
            contract = model.snn_component_contract
            print('Component forward contract:', contract)
            hybrid = '_hybrid_keras_head' if contract['head_runtime'] == 'keras_qat' else ''
            results_filename = args.checkpoint + prefix + '_snn_real_units_v1' + hybrid + '_results.txt'

    else:
        ckpt_extension = '.'+args.checkpoint.split('.')[-1]
        if ckpt_extension == '.h5':
            model = tf.keras.models.load_model(
                args.checkpoint, 
                custom_objects={
                    'BatchUnsqueezeCTCLoss': BatchUnsqueezeCTCLoss,
                }
            )
        elif ckpt_extension == '.keras':
            model = tf_keras.saving.load_model(args.checkpoint)
            if args.use_quantized_model:
                raise ValueError(
                    '--use-quantized-model requires the checkpoint directory so '
                    'the separate *_q.keras module artifacts can be loaded.'
                )
            elif args.use_snn:
                print('Using snn Akida model for testing')
                model.set_mode('snn')
        elif os.path.exists(os.path.join(args.checkpoint, 'model.keras')):
            filepath = os.path.join(args.checkpoint, 'model.keras')
            if has_quantized_artifacts:
                print('Detected quantized checkpoint artifacts. Loading quantized submodels from checkpoint folder.')
                model = _instantiate_model_from_recipe()
                model.load_quantized_model(args.checkpoint)
                print('Using quantized Akida model for testing')
                results_filename = args.checkpoint + prefix + '_q_results.txt'
            else:
                model = tf_keras.saving.load_model(filepath)
                if args.use_quantized_model:
                    print('Using quantized Akida model for testing')
                    model.set_mode('quantized')
                elif args.use_snn:
                    print('Using snn Akida model for testing')
                    model.set_mode('snn')
        else:
            raise ValueError(f'Unsupported checkpoint extension: {ckpt_extension}')
        if not (has_quantized_artifacts and os.path.exists(os.path.join(args.checkpoint, 'model.keras'))):
            results_filename = args.checkpoint.replace(ckpt_extension, prefix + '_results.txt')
            

    test_data = dataset
    compute_command_accuracy = _is_navir_task(recipe)

    _run_word_level_test(
        model, test_data, blank_index, recipe, args, results_filename,
        zarr_dataset,
        compute_command_accuracy=compute_command_accuracy,
    )


def _run_word_level_test(model, test_data, blank_index, recipe, args,
                         results_filename, zarr_dataset,
                         compute_command_accuracy=False):
    """Original word-level evaluation path."""
    wer_callback = WERCallback(val_data=test_data, blank_index=blank_index, log_dir=None, model=model)

    if args.eval_method == 'naive':
        wer_score, gts, preds = wer_callback.on_epoch_end(epoch=0, verbose=True)
    elif args.eval_method == 'beam':
        dataset_name = _detect_dataset(recipe)
        cli_path = args.grid_grammar if dataset_name == 'GRID' else args.navir_grammar
        possible_sentences_file = _resolve_grammar_path(
            dataset_name,
            cli_path=cli_path,
            config_path=args.config,
        )

        wer_score, gts, preds = wer_callback.on_epoch_end_beam_search(
            epoch=0,
            verbose=True,
            possible_sentences_file=possible_sentences_file,
            zarr_data_path=recipe['data_params']['zarr_data_path'])

    def nums_to_text(nums, vocab):
        if not nums:
            return ''
        nums = nums.split(sep=' ')
        words = [vocab[int(n)] for n in nums if n != blank_index]
        return ' '.join(words)

    text_gts = [nums_to_text(gt, zarr_dataset.attrs['vocabulary']) for gt in gts]
    text_preds = [nums_to_text(pred, zarr_dataset.attrs['vocabulary']) for pred in preds]
    statistics = word_error_statistics(text_gts, text_preds)
    results_filename = args.results_file or results_filename
    results_filename = _results_filename_with_wer(
        results_filename, statistics['corpus_wer']
    )

    command_accuracy = None
    if compute_command_accuracy:
        command_triplet_matches = [
            infer_triplet(gt) == infer_triplet(pred)
            for gt, pred in zip(text_gts, text_preds)
        ]
        command_accuracy = (
            sum(command_triplet_matches) / len(command_triplet_matches)
            if command_triplet_matches else 0.0
        )

    deduplicated_statistics = None
    if args.eval_method == 'naive':
        deduplicated = [collapse_consecutive_duplicates(pred) for pred in text_preds]
        deduplicated_statistics = word_error_statistics(text_gts, deduplicated)

    with open(results_filename, "w") as f:
        f.write(f"Corpus WER: {statistics['corpus_wer']:.6f}\n")
        f.write(f"Mean utterance WER: {statistics['mean_utterance_wer']:.6f}\n")
        if command_accuracy is not None:
            f.write(f"Command Accuracy (cmd,obj,loc): {command_accuracy:.3f}\n")
        if deduplicated_statistics is not None:
            f.write(
                "Corpus WER without consecutive duplicates: "
                f"{deduplicated_statistics['corpus_wer']:.6f}\n"
            )
            f.write(
                "Mean utterance WER without consecutive duplicates: "
                f"{deduplicated_statistics['mean_utterance_wer']:.6f}\n"
            )
        f.write('-' * 20 + "\n")

        for gt, pred, wer in tqdm(list(zip(
            text_gts, text_preds, statistics['utterance_wers']
        ))):
            f.write(gt + "\n")
            f.write(pred + "\n")
            f.write(f"WER: {wer:.3f}\n")
            f.write('-' * 20 + "\n")

    print(f"Corpus WER: {statistics['corpus_wer']:.6f}")
    print(f"Mean utterance WER: {statistics['mean_utterance_wer']:.6f}")
    if command_accuracy is not None:
        print(f"Command Accuracy (cmd,obj,loc): {command_accuracy:.3f}")
    if deduplicated_statistics is not None:
        print(
            "Corpus WER without consecutive duplicates: "
            f"{deduplicated_statistics['corpus_wer']:.6f}"
        )
    print(f"Results written to: {results_filename}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test Akida model on GRID dataset (sentence prediction)')
    parser.add_argument('--checkpoint', '-c', type=str, default=None,
                        help='Path to checkpoint to perform testing on')
    parser.add_argument('--recipe', '-r', type=str, default=None)
    parser.add_argument('--index-data', '-i', action='store_true')
    parser.add_argument('--use-quantized-model', action='store_true')
    parser.add_argument('--noise-aug-ratio', '-n', type=float, default=None, help='Ratio of test samples to apply noise augmentation to (default: None, same as recipe)')
    parser.add_argument('--snr-db', type=float, default=None, help='SNR in dB to use for noise augmentation during testing (default: None, same as recipe)')
    parser.add_argument('--eval-method', type=str, default='beam', choices=['naive', 'beam'], help='Method to use for evaluation (default: naive)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'gpu'], default='auto',
                        help='TensorFlow execution device (default: auto)')
    parser.add_argument('--use-snn', action='store_true', help='Convert quantized model to SNN using cnn2snn.convert')
    parser.add_argument('--grid-grammar', type=str, default=None,
                        help='Path to the GRID sentence grammar used by beam search')
    parser.add_argument('--navir-grammar', type=str, default=None,
                        help='Path to the NAVIR sentence grammar used by beam search')
    parser.add_argument('--config', type=str, default=None,
                        help='Optional config.yaml fallback for grammar paths')
    parser.add_argument('--results-file', type=str, default=None,
                        help='Use this output path base instead of writing beside the checkpoint; the corpus WER percentage is appended to the filename')
    parser.add_argument(
        '--override', action='append', default=[], metavar='KEY::PATH=VALUE',
        help='Override a nested recipe value; repeat for multiple values (values use YAML syntax)',
    )
    args = parser.parse_args()
    main(args)
