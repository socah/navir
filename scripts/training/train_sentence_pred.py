# from akida_models.imagenet import get_preprocessed_samples
from cnn2snn import set_akida_version, AkidaVersion
# from akida_models import akidanet_imagenet_pretrained
import tf_keras
from tf_keras.callbacks import TensorBoard
import tensorflow as tf
import sys
import argparse
import os
import shutil
import zarr
import hydra
import datetime
import json
import logging
import quantizeml
import gc
import shlex
import ubuntu_namer
script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), '..', '..'))
from dataset.dataset_sentence import SentenceDataset
from utils import general_utils
from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss
from utils.ctc_training import CTCFeasibilityLogger, CTCFeasibilityTrainingMixin
from utils.checkpointer import CustomCheckpointer
from utils.run_naming import resumed_friendly_name
from utils.word_error_rate_callback import WERWithNoDuplicatesCallback
from utils.experiment_provenance import provenance_record, write_json, snapshot_provenance_inputs, training_signature
from tf_keras.callbacks import ReduceLROnPlateau
import models.efficient_avsr  # Registers conventional baseline layers.
logging.getLogger().addHandler(logging.StreamHandler())


def _write_run_metadata(log_dir, args, seed, argv=None):
    argv = list(sys.argv if argv is None else argv)
    command = [sys.executable, *argv]
    metadata = {
        'seed': seed,
        'command': shlex.join(command),
        'argv': argv,
        'arguments': vars(args),
    }
    with open(os.path.join(log_dir, 'run_metadata.json'), 'w', encoding='utf-8') as file:
        json.dump(metadata, file, indent=2, sort_keys=True)
        file.write('\n')


def _parse_epoch_from_ckpt_path(path):
    """Parse the epoch index out of a CustomCheckpointer-style path.

    Recognizes patterns like `last_epoch_42_score_X/model.keras`,
    `best_epoch_5_score_X.keras`, etc. Looks at the path basename and a
    few parent levels. Returns None if no `epoch_<int>` segment is found.
    """
    import re
    p = path.rstrip('/')
    for _ in range(3):
        m = re.search(r'epoch_(\d+)', os.path.basename(p))
        if m:
            return int(m.group(1))
        p = os.path.dirname(p)
        if not p:
            break
    return None


def _optimizer_variables(optimizer):
    """Return the optimizer's state variables as a flat list (or [] if unavailable).

    Handles both Keras 2.x legacy optimizers (which only expose `.weights`) and
    the new-style Keras optimizers (`.variables`, sometimes a method).
    """
    vars_attr = getattr(optimizer, 'variables', None)
    if vars_attr is None:
        return list(getattr(optimizer, 'weights', []) or [])
    try:
        return list(vars_attr() if callable(vars_attr) else vars_attr)
    except Exception:
        return list(getattr(optimizer, 'weights', []) or [])


def _capture_optimizer_state(optimizer):
    """Snapshot optimizer state. Returns list of (name, numpy_value) tuples."""
    if optimizer is None:
        return []
    # Legacy path first (cheap, returns numpy arrays directly)
    if hasattr(optimizer, 'get_weights'):
        try:
            weights = optimizer.get_weights()
            if weights:
                return [(str(i), w) for i, w in enumerate(weights)]
        except Exception:
            pass
    snap = []
    for i, v in enumerate(_optimizer_variables(optimizer)):
        try:
            val = v.numpy() if hasattr(v, 'numpy') else tf_keras.backend.get_value(v)
            name = getattr(v, 'name', None) or getattr(v, 'path', None) or str(i)
            snap.append((name, val))
        except Exception:
            pass
    return snap


def _restore_optimizer_state(optimizer, snapshot):
    """Restore a previously captured optimizer snapshot. Returns count restored."""
    if not snapshot or optimizer is None:
        return 0
    # Legacy path
    if hasattr(optimizer, 'set_weights') and not hasattr(optimizer, 'variables'):
        try:
            optimizer.set_weights([w for _, w in snapshot])
            return len(snapshot)
        except Exception:
            pass
    vars_list = _optimizer_variables(optimizer)
    if not vars_list:
        return 0
    if len(vars_list) != len(snapshot):
        raise ValueError(
            f'Optimizer variable count mismatch: current optimizer has {len(vars_list)} '
            f'variables, snapshot has {len(snapshot)}. Skipping buffer transfer.'
        )
    snap_by_name = {n: w for n, w in snapshot}
    restored = 0
    # Prefer name-based pairing when names line up
    name_matches = sum(
        1 for v in vars_list
        if (getattr(v, 'name', None) or getattr(v, 'path', None)) in snap_by_name
    )
    if name_matches == len(vars_list):
        for v in vars_list:
            name = getattr(v, 'name', None) or getattr(v, 'path', None)
            w = snap_by_name[name]
            if tuple(v.shape) != tuple(w.shape):
                raise ValueError(f'Shape mismatch for optimizer var {name}: '
                                 f'{tuple(v.shape)} vs {tuple(w.shape)}')
            v.assign(w)
            restored += 1
        return restored
    # Positional fallback
    for v, (_, w) in zip(vars_list, snapshot):
        if tuple(v.shape) != tuple(w.shape):
            raise ValueError(f'Shape mismatch in positional optimizer transfer: '
                             f'{tuple(v.shape)} vs {tuple(w.shape)}')
        v.assign(w)
        restored += 1
    return restored


def _is_model_already_quantized(model):
    """Heuristic check for whether `model` has already been quantized.

    Covers two backends used in this repo:
    - Akida-style models that set `_has_quantized_models` after `model.quantize()`.
    - quantizeml-style models whose layers come from the `quantizeml.layers` module.
    """
    try:
        if getattr(model, '_has_quantized_models', False):
            return True
        if getattr(model, 'mode', None) == 'quantized':
            return True
        for layer in getattr(model, 'layers', []):
            module_name = (type(layer).__module__ or '')
            if 'quantizeml' in module_name:
                return True
    except Exception:
        pass
    return False

# gpus = tf.config.list_physical_devices('GPU')
# for gpu in gpus:
#     tf.config.experimental.set_memory_growth(gpu, True)

def main(args):
    recipe = general_utils.yaml_to_dict(args.recipe)
    training_params = recipe.get('training_params', {})
    if args.epochs is not None:
        training_params['epochs'] = args.epochs
    seed = args.seed if args.seed is not None else int(training_params.get('seed', 42))
    if args.resume_checkpoint is not None:
        friendly_name = '_' + resumed_friendly_name(args.resume_checkpoint)
    else:
        friendly_name = '_' + ubuntu_namer.generate_name().lower().replace(' ', '_')
    general_utils.set_random_seed(seed)
    # Clear CUDA memory from previous executions
    tf_keras.backend.clear_session()
    tf.keras.backend.clear_session()
    gc.collect()
    
    # Configure GPU memory growth to avoid OOM
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU memory growth enabled for {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"Memory growth setting failed: {e}")
    # import pdb; pdb.set_trace()
    current_time = datetime.datetime.now()
    current_time = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    suffix = '_quant' if args.quantize else ''
    log_dir = os.path.join(
        recipe['logs_path'],
        f"runs/{recipe['experiment_name']}/{current_time}{friendly_name}_seed{seed}{suffix}",
    )
    os.makedirs(log_dir, exist_ok=True)
    shutil.copy2(args.recipe, os.path.join(log_dir, 'recipe.yaml'))
    _write_run_metadata(log_dir, args, seed)
    dir_checkpoint = f'{log_dir}/checkpoints/'

    data_params = dict(recipe['data_params'])
    if args.epochs is not None and args.epochs <= 0:
        print('Disabling memory-cache warmup for quantization-only execution.')
        data_params.update({
            'audio_memory_cache_samples': 0,
            'video_memory_cache_samples': 0,
            'noise_memory_cache_clips': 0,
            'audio_memory_cache_fraction': 0,
            'video_memory_cache_fraction': 0,
            'noise_memory_cache_fraction': 0,
        })

    dataset_class = SentenceDataset(
        file_index='read' if not args.index_data else 'write',
        split='train',
        shuffle=True,
        **data_params,
    )

    dataset = dataset_class.create_tf_dataset()

    val_dataset_class = SentenceDataset(
        file_index='read',
        split='val',
        shuffle=False,
        **data_params,
    )
    val_dataset = val_dataset_class.create_tf_dataset()
    provenance = provenance_record(
        recipe, args.recipe, os.path.dirname(os.path.dirname(os.path.dirname(script_path))),
        datasets=(dataset_class, val_dataset_class), artifact=args.resume_checkpoint,
        settings={'training_seed': seed, 'arguments': vars(args),
                  'validation_policy': 'shared_validation_evaluation',
                  'historical_recovery': False},
    )
    write_json(os.path.join(log_dir, 'provenance.json'), provenance)
    snapshot_provenance_inputs(provenance, os.path.join(log_dir, 'provenance_inputs'),
                               os.path.dirname(os.path.dirname(os.path.dirname(script_path))))

    label_type = recipe['data_params'].get('label_type', 'word')
    if label_type != 'word':
        raise ValueError('Only word-level SentenceDataset recipes are supported.')

    zarr_dataset = zarr.open(recipe['data_params']['zarr_data_path'], mode='r')
    vocab_size = len(zarr_dataset.attrs['vocabulary'])
    word_to_idx = {word: i for i, word in enumerate(zarr_dataset.attrs['vocabulary'])}
    blank_index = word_to_idx['sil']
    print(f'Word-level mode: vocab_size={vocab_size}, blank_index={blank_index}')
    
    try:
        sample = next(iter(dataset))
    except tf.errors.OutOfRangeError:
        pass

    # print(sample[0].shape.as_list())
    # print(sample[1].shape.as_list())
    # import pdb; pdb.set_trace()
    # print(sample[0].shape, sample[1].shape)
    # input()
    # print('test input:', sample[0].shape, sample[1].shape)

    ckpt_loaded = False
    resumed_lr = None
    resumed_optimizer_weights = None
    input_data, labels = sample


    with set_akida_version(AkidaVersion.v1):
        if (args.resume_checkpoint is not None
            and (args.resume_checkpoint.endswith('.keras') or os.path.exists(os.path.join(args.resume_checkpoint, 'model.keras')))
            ):
            print(f'Loading model from checkpoint: {args.resume_checkpoint}')
            if os.path.isdir(args.resume_checkpoint):
                resume_checkpoint_path = os.path.join(args.resume_checkpoint, 'model.keras')
            else:
                resume_checkpoint_path = args.resume_checkpoint
            model_keras = tf_keras.saving.load_model(resume_checkpoint_path)
            ckpt_loaded = True

            already_quantized = _is_model_already_quantized(model_keras)
            will_quantize_now = args.quantize and not already_quantized
            if args.quantize and getattr(model_keras, 'conventional_baseline', False):
                raise ValueError('Efficient ANN baselines use scripts/deployment/export_tflite.py for INT8; Akida QAT is not applicable.')
            if args.quantize and already_quantized:
                print('Loaded checkpoint is already quantized — skipping re-quantization.')
                # model.keras only stores the float branch + `_has_quantized_models`
                # flag; the `*_q.keras` sub-models live alongside it and must be
                # loaded explicitly. load_quantized_model() also calls set_mode.
                if os.path.isdir(args.resume_checkpoint):
                    ckpt_folder = args.resume_checkpoint
                else:
                    ckpt_folder = os.path.dirname(args.resume_checkpoint)
                if hasattr(model_keras, 'load_quantized_model'):
                    print(f'Loading quantized sub-models from: {ckpt_folder}')
                    model_keras.load_quantized_model(ckpt_folder)
                else:
                    model_keras.set_mode('quantized')
            if args.resume_lr and getattr(model_keras, 'optimizer', None) is not None:
                try:
                    resumed_lr = float(tf_keras.backend.get_value(model_keras.optimizer.learning_rate))
                    print(f'Will resume training with learning rate from checkpoint: {resumed_lr}')
                except Exception as e:
                    print(f'Could not read learning rate from loaded optimizer: {e}')

                # Snapshot Adam buffers (m, v, iterations) so they survive the upcoming
                # recompile, which would otherwise replace the optimizer. Skip only when we
                # are about to mutate the trainable-variable structure via quantization —
                # already-quantized checkpoints keep the same structure and can transfer.
                if not will_quantize_now:
                    try:
                        snapshot = _capture_optimizer_state(model_keras.optimizer)
                        try:
                            iter_val = int(tf_keras.backend.get_value(model_keras.optimizer.iterations))
                        except Exception:
                            iter_val = None
                        if not snapshot:
                            print('No optimizer state variables to capture; skipping buffer transfer.')
                        elif iter_val == 0:
                            # tf_keras.saving.load_model() prints a warning like
                            # "Skipping variable loading for optimizer 'Adam'..." when the
                            # saved and current optimizer variable counts differ. The
                            # loaded optimizer is then left at defaults (iterations=0,
                            # zero m/v), so transferring it would just wipe the fresh
                            # optimizer with zeros. Detect and skip.
                            print('Loaded optimizer has iterations=0 — saved state was not '
                                  'restored by load_model (likely variable count mismatch '
                                  "with the current model). Skipping Adam buffer transfer; "
                                  'LR will still be reused if --resume-lr is set.')
                        else:
                            resumed_optimizer_weights = snapshot
                            print(f'Captured {len(snapshot)} optimizer state buffers from '
                                  f'checkpoint (iterations={iter_val})')
                    except Exception as e:
                        print(f'Could not capture optimizer state buffers: {e}')
                
            if will_quantize_now:
                print('Quantizing loaded model...')
                if hasattr(model_keras, 'quantize') and hasattr(model_keras, 'set_mode'):
                    model_keras.quantize()
                    model_keras.set_mode('quantized')
                else:
                    qparams = quantizeml.models.QuantizationParams(
                        input_weight_bits=8,
                        weight_bits=4,
                        activation_bits=4,
                        output_bits=4,
                        per_tensor_activations=True,
                        input_dtype="uint8",
                    )
                    model_keras = quantizeml.models.quantize(model_keras, qparams=qparams)
                                            # samples=dataset)
            _ = model_keras(input_data)
        else:

            if 'model' not in recipe:
                raise ValueError('Recipe does not contain a model configuration.')
            model_keras = hydra.utils.instantiate(
                recipe['model'],
                vocab_size=vocab_size,
                n_frames=recipe['data_params']['video_window_size'],
                _recursive_=False,
            )

            if args.quantize:
                if getattr(model_keras, 'conventional_baseline', False):
                    raise ValueError('Efficient ANN baselines use scripts/deployment/export_tflite.py for INT8; Akida QAT is not applicable.')
                print('Quantizing model...')
                if hasattr(model_keras, 'quantize') and hasattr(model_keras, 'set_mode'):
                    model_keras.quantize()
                    model_keras.set_mode('quantized')
                else:
                    qparams = quantizeml.models.QuantizationParams(
                        input_weight_bits=8,
                        weight_bits=4,
                        activation_bits=4,
                        output_bits=4,
                        per_tensor_activations=True,
                        input_dtype="uint8",
                    )
                    model_keras = quantizeml.models.quantize(model_keras, qparams=qparams)
            _ = model_keras(input_data)
        model_keras.summary()
        # import pdb; pdb.set_trace()

    epochs = int(training_params['epochs'])
    initial_epoch = 0
    if args.initial_epoch is not None:
        initial_epoch = args.initial_epoch
        print(f'Starting from epoch {initial_epoch} (set by --initial-epoch)')
    elif ckpt_loaded and args.resume_epoch:
        parsed = _parse_epoch_from_ckpt_path(args.resume_checkpoint)
        if parsed is not None:
            initial_epoch = parsed + 1
            print(f'Auto-detected resume epoch from checkpoint path: '
                  f'continuing from epoch {initial_epoch} (last completed: {parsed})')
        else:
            print('--resume-epoch set but could not parse epoch from checkpoint path; starting at epoch 0')

    schedule_name = str(training_params.get('lr_schedule', 'plateau')).lower()
    configured_lr = float(training_params.get('learning_rate', 1e-3))
    initial_lr = resumed_lr if resumed_lr is not None else configured_lr
    if resumed_lr is not None:
        print(f'Compiling optimizer with resumed learning rate: {initial_lr}')

    scheduler_callbacks = []
    if schedule_name == 'cosine':
        learning_rate = tf_keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=configured_lr,
            decay_steps=max(1, int(training_params['epochs']) * len(dataset_class)),
            alpha=float(training_params.get('cosine_min_lr_ratio', 0.0)),
        )
    elif schedule_name == 'plateau':
        learning_rate = initial_lr
        scheduler_callbacks.append(ReduceLROnPlateau(
            monitor='val_loss',
            factor=float(training_params.get('lr_reduce_factor', 0.75)),
            patience=int(training_params.get('lr_patience', 5)),
            min_lr=float(training_params.get('min_learning_rate', 1e-6)),
            verbose=1,
        ))
    else:
        raise ValueError(f'Unsupported lr_schedule: {schedule_name}')

    optimizer_kwargs = {
        'learning_rate': learning_rate,
        'weight_decay': float(training_params.get('weight_decay', 1e-4)),
    }
    optimizer_name = str(training_params.get('optimizer', 'adam')).lower()
    if optimizer_name == 'adamw':
        optimizer = tf_keras.optimizers.AdamW(**optimizer_kwargs)
    elif optimizer_name == 'adam':
        optimizer = tf_keras.optimizers.Adam(**optimizer_kwargs)
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_name}')

    model_keras.compile(
        optimizer=optimizer,
        loss=BatchUnsqueezeCTCLoss(time_dim=dataset_class.num_windows, blank_index=blank_index,
                                  mask_infeasible=bool(training_params.get('ctc_mask_infeasible', False))),
    )

    # Resume from checkpoint if specified
    if args.resume_checkpoint is not None and os.path.isfile(args.resume_checkpoint) and not ckpt_loaded:
        print(f'Resuming training from checkpoint: {args.resume_checkpoint}')
        model_keras.load_weights(args.resume_checkpoint)

    optimizer_state_restored = False
    if resumed_optimizer_weights is not None:
        try:
            trainable_vars = model_keras.trainable_variables
            if hasattr(model_keras.optimizer, 'build'):
                model_keras.optimizer.build(trainable_vars)
            elif hasattr(model_keras.optimizer, '_create_all_weights'):
                model_keras.optimizer._create_all_weights(trainable_vars)
            restored = _restore_optimizer_state(model_keras.optimizer, resumed_optimizer_weights)
            optimizer_state_restored = restored > 0
            try:
                iter_val = int(tf_keras.backend.get_value(model_keras.optimizer.iterations))
            except Exception:
                iter_val = '?'
            print(f'Restored Adam optimizer state ({restored} buffers, iterations={iter_val})')
        except Exception as e:
            print(f'Could not restore Adam optimizer state onto fresh optimizer '
                  f'(continuing without buffer transfer): {e}')

    if schedule_name == 'cosine' and ckpt_loaded and args.resume_lr and not optimizer_state_restored:
        schedule_epoch = initial_epoch
        if args.initial_epoch is None and schedule_epoch == 0:
            parsed = _parse_epoch_from_ckpt_path(args.resume_checkpoint)
            schedule_epoch = parsed + 1 if parsed is not None else 0
        if schedule_epoch > 0:
            schedule_step = schedule_epoch * len(dataset_class)
            model_keras.optimizer.iterations.assign(schedule_step)
            print(f'Resumed cosine schedule at optimizer step {schedule_step}')
        elif resumed_lr is not None:
            print('Warning: could not infer a cosine schedule offset from the checkpoint path; '
                  'the schedule restarts from its configured initial learning rate.')

    train_data, val_data = dataset, val_dataset
    ctc_callbacks = []
    if training_params.get('ctc_mask_infeasible', False):
        if not isinstance(model_keras, CTCFeasibilityTrainingMixin):
            raise ValueError('Masked CTC requires a model supporting feasible-example averaging and skipped updates')
        train_data = dataset_class.create_tf_dataset(include_ctc_metadata=True)
        val_data = val_dataset_class.create_tf_dataset(include_ctc_metadata=True)
        ctc_callbacks = [CTCFeasibilityLogger(os.path.join(log_dir, 'ctc_feasibility'),
                                              dataset_class, val_dataset_class)]

    cache_callbacks = []
    if dataset_class.memory_cache_summary() or val_dataset_class.memory_cache_summary():
        def report_memory_cache(epoch, logs=None):
            for split_name, data in (("train", dataset_class), ("val", val_dataset_class)):
                summary = data.memory_cache_summary()
                if summary:
                    print(f"Memory cache after epoch {epoch + 1} ({split_name}): {summary}")

        cache_callbacks.append(tf_keras.callbacks.LambdaCallback(on_epoch_end=report_memory_cache))
    
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=0, write_graph=False, write_images=False, update_freq='epoch')
    # tensorboard_batch_callback = TensorBoard(log_dir=log_dir, histogram_freq=0, write_graph=True, write_images=False, update_freq='batch')

    if args.calculate_wer:
        wer_callback = WERWithNoDuplicatesCallback(
            val_data=val_dataset,
            blank_index=blank_index,
            log_dir=os.path.join(log_dir, 'val_wer'),
            dataset_name="Validation",
            compute_every=5,
            quantized_execution=getattr(args, 'qat_wer_execution', 'graph'),
        )
        wer_callbacks = [wer_callback]
    else:
        print("WER calculation disabled. To enable, use --calculate-wer flag when running the script.")
        wer_callbacks = []

    # checkpoint_callback = ModelCheckpoint(
    #     filepath=dir_checkpoint+'/best_model_{epoch:02d}_{val_loss:.4f}.keras',
    #     monitor='val_loss',
    #     save_best_only=False,
    #     save_weights_only=False,
    #     mode='min',
    #     verbose=1,
    #     save_format='tf'
    # )
    checkpointer = CustomCheckpointer(
        ckpt_dir=dir_checkpoint,
        monitor='val_loss',
        weights_only=False,
        saving_modes=recipe['data_params'].get('saving_modes', ['last 2', 'best 5', 'every 10'])
    )
    if recipe.get('checkpoint_selection') == 'lineage_best' and initial_epoch > 0:
        from utils.checkpoint_lineage import preserve_lineage_best
        inherited = preserve_lineage_best(
            dir_checkpoint, args.resume_checkpoint, recipe, seed, initial_epoch,
            quantized=bool(args.quantize or _is_model_already_quantized(model_keras)),
        )
        provenance['settings']['checkpoint_selection'] = {
            'policy': 'best_validation_loss_over_lineage', 'inherited': inherited,
        }
        write_json(os.path.join(log_dir, 'lineage_selection.json'), provenance['settings']['checkpoint_selection'])
    elif recipe.get('continuation') and not args.quantize:
        raise ValueError('This continuation recipe requires a chronological --resume-checkpoint and --resume-epoch')
    # last_epoch_callback = ModelCheckpoint(
    #     filepath=dir_checkpoint+'/last_epoch_{epoch:02d}_{val_accuracy:.4f}.h5',
    #     save_best_only=False,
    #     verbose=1
    # )

    if initial_epoch >= epochs > 0:
        print(f'initial_epoch ({initial_epoch}) >= epochs ({epochs}); fit() will not iterate. '
              f'Increase epochs in the recipe to train further.')

    if epochs <= 0:
        print("Epochs = 0 → quantization only.")

        checkpointer.set_model(model_keras)

        ckpt_args = {
            "model": model_keras,
            "epoch": 0,
            "monitor_val": 0.0
        }

        checkpointer.save_ckpt(ckpt_args, "quantized_only")

        print("Quantized checkpoint saved.")
        write_json(os.path.join(log_dir, 'training_status.json'),
                   {'status': 'quantized_only', 'seed': seed, 'epochs': 0})
        return

    write_json(os.path.join(log_dir, 'provenance.json'), provenance)

    history = model_keras.fit(
        train_data,
        validation_data=val_data,
        epochs=recipe['training_params']['epochs'],
        initial_epoch=initial_epoch,
        verbose=1,
        callbacks=ctc_callbacks+[tensorboard_callback, checkpointer]+scheduler_callbacks+wer_callbacks+cache_callbacks,
    )
    write_json(os.path.join(log_dir, 'training_status.json'),
               {'status': 'completed', 'seed': seed, 'epochs': epochs, 'initial_epoch': initial_epoch,
                'completed_epochs': [int(epoch) for epoch in history.epoch]})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Akida model on GRID dataset (sentence prediction)')
    parser.add_argument('--resume-checkpoint', '-c', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    parser.add_argument('--resume-lr', action='store_true',
                        help='When resuming from a .keras checkpoint, reuse the decayed learning rate stored in the saved optimizer instead of restarting from the default 1e-3. Also transfers Adam optimizer buffers (m, v, iterations) onto the fresh optimizer when the trainable variable structure is unchanged (i.e. not quantizing).')
    parser.add_argument('--resume-epoch', action='store_true',
                        help='When resuming from a checkpoint, auto-detect the epoch index from the checkpoint filename (e.g. "last_epoch_42_score_X" → continue from epoch 43). Ignored if --initial-epoch is set explicitly.')
    parser.add_argument('--qat-wer-execution', choices=('graph', 'eager'), default='graph',
                        help='QAT epoch-end WER inference only: parity-gated graph or original eager predict; training steps are unchanged.')
    parser.add_argument('--initial-epoch', type=int, default=None,
                        help='Explicit starting epoch passed to model.fit(initial_epoch=...). Overrides --resume-epoch auto-detection.')
    parser.add_argument('--recipe', '-r', type=str, required=True,
                        help='Path to a resolved word-level SentenceDataset training recipe')
    parser.add_argument('--index-data', '-i', action='store_true')
    parser.add_argument('--quantize', action='store_true')
    parser.add_argument('--calculate-wer', action='store_true')
    parser.add_argument('--seed', type=int, default=None,
                        help='Training seed; overrides training_params.seed')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs; overrides training_params.epochs')
    args = parser.parse_args()
    main(args)
