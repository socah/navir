"""Opt-in masked CTC fitting; recognition datasets remain unfiltered."""
from collections import Counter
from pathlib import Path

import tensorflow as tf
import tf_keras

from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss, ctc_feasible_mask, ctc_required_steps
from utils.experiment_provenance import sample_record, write_json


class CTCFeasibilityTrainingMixin:
    @property
    def _masked_ctc(self):
        return isinstance(getattr(self, "loss", None), BatchUnsqueezeCTCLoss) and self.loss.mask_infeasible

    def compile(self, *args, **kwargs):
        loss = kwargs.get("loss", args[1] if len(args) > 1 else None)
        if isinstance(loss, BatchUnsqueezeCTCLoss) and loss.mask_infeasible and len(args) < 5:
            # Dataset item three is our recording metadata, not metric weights.
            # Suppress Keras evaluate()'s generic sample-weight warning.
            kwargs.setdefault("weighted_metrics", [])
        super().compile(*args, **kwargs)
        if self._masked_ctc:
            # Training bookkeeping is not part of neural parameter counts or
            # deployed model weights. Keras still resets it through metrics.
            object.__setattr__(self, "_ctc_loss_tracker", tf_keras.metrics.Mean(name="loss"))
            object.__setattr__(self, "_ctc_feasible_tracker", tf_keras.metrics.Sum(name="ctc_feasible_examples"))
            object.__setattr__(self, "_ctc_excluded_tracker", tf_keras.metrics.Sum(name="ctc_excluded_examples"))
            object.__setattr__(self, "_ctc_skipped_tracker", tf_keras.metrics.Sum(name="ctc_skipped_batches"))

    def get_compile_config(self):
        return super().get_compile_config()

    def compile_from_config(self, config):
        # Keras cannot automatically restore a class overriding compile().
        # Explicitly deserialize the same config for both legacy and masked runs.
        config = tf_keras.saving.deserialize_keras_object(config)
        self.compile(**config)
        if self.built and hasattr(self.optimizer, "build"):
            self.optimizer.build(self.trainable_variables)

    @property
    def metrics(self):
        if self._masked_ctc and hasattr(self, "_ctc_loss_tracker"):
            return [self._ctc_loss_tracker, self._ctc_feasible_tracker,
                    self._ctc_excluded_tracker, self._ctc_skipped_tracker]
        return super().metrics

    def _ctc_results(self):
        result = {metric.name: metric.result() for metric in self.metrics}
        result["loss"] = tf.where(self._ctc_loss_tracker.count > 0, result["loss"], tf.constant(float("nan")))
        return result

    def _record_ctc(self, y, metadata, feasible, split):
        hook = getattr(self, "_ctc_record_hook", None)
        if hook is not None and metadata is not None:
            operation = tf.py_function(
                lambda ids, base, required, current, mask: hook(split, ids, base, required, current, mask),
                [metadata["record_index"], metadata["baseline_steps"], ctc_required_steps(y), y[:, -1], feasible],
                Tout=tf.int32,
            )
            with tf.control_dependencies([operation]):
                feasible = tf.identity(feasible)
        return feasible

    def _masked_step(self, data, training):
        x, y = data[:2]
        metadata = data[2] if len(data) == 3 else None
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Masked CTC uses recording metadata, not external sample weights")
        feasible = self._record_ctc(y, metadata, ctc_feasible_mask(y), "train" if training else "val")
        count = tf.reduce_sum(tf.cast(feasible, tf.float32))
        self._ctc_feasible_tracker.update_state(count)
        self._ctc_excluded_tracker.update_state(tf.cast(tf.shape(y)[0], tf.float32) - count)
        self._ctc_skipped_tracker.update_state(tf.cast(count == 0, tf.float32))

        def forward_and_loss():
            logits = self(x, training=training)
            per_example = tf.boolean_mask(self.loss.call(y, logits), feasible)
            regularization = tf.add_n(self.losses) if self.losses else tf.constant(0.0, per_example.dtype)
            objective = tf.reduce_mean(per_example) + regularization
            self._ctc_loss_tracker.update_state(per_example + regularization)
            return objective

        def eligible_batch():
            if training:
                with tf.GradientTape() as tape:
                    objective = forward_and_loss()
                    scaled = self.optimizer.get_scaled_loss(objective) if hasattr(self.optimizer, "get_scaled_loss") else objective
                gradients = tape.gradient(scaled, self.trainable_variables)
                if hasattr(self.optimizer, "get_unscaled_gradients"):
                    gradients = self.optimizer.get_unscaled_gradients(gradients)
                pairs = [(gradient, variable) for gradient, variable in zip(gradients, self.trainable_variables) if gradient is not None]
                self.optimizer.apply_gradients(pairs)
            else:
                objective = forward_and_loss()
            return objective

        # No model forward/BN state updates, optimizer step, decay or moment
        # updates for an entirely infeasible batch.
        tf.cond(tf.reduce_any(feasible), eligible_batch, lambda: tf.constant(0.0))
        return self._ctc_results()

    def train_step(self, data):
        return self._masked_step(data, True) if self._masked_ctc else super().train_step(data)

    def test_step(self, data):
        return self._masked_step(data, False) if self._masked_ctc else super().test_step(data)


class CTCFeasibilityLogger(tf_keras.callbacks.Callback):
    """Per-epoch counts by recording/speaker, without publishing private IDs."""
    def __init__(self, output, train_dataset, val_dataset):
        super().__init__()
        self.output = Path(output)
        self.datasets = {"train": train_dataset, "val": val_dataset}
        speakers = sorted({sample["speaker"] for dataset in self.datasets.values() for sample in dataset.sample_idxs})
        self.folds = {speaker: index + 1 for index, speaker in enumerate(speakers)}
        self.counts = {}

    def set_model(self, model):
        super().set_model(model)
        object.__setattr__(model, "_ctc_record_hook", self.record_batch)
        model.train_function = None
        model.test_function = None

    def on_epoch_begin(self, epoch, logs=None):
        self.counts = {split: {"presentations": 0, "excluded": Counter(), "baseline": Counter(),
                               "augmentation": Counter(), "skipped_batches": 0} for split in self.datasets}

    def record_batch(self, split, ids, base, required, current, mask):
        values = self.counts[split]
        values["presentations"] += len(ids)
        values["skipped_batches"] += int(not bool(tf.reduce_any(mask)))
        for index, baseline, need, eligible in zip(ids.numpy(), base.numpy(), required.numpy(), mask.numpy()):
            if not eligible:
                values["excluded"][int(index)] += 1
                values["baseline" if baseline < need else "augmentation"][int(index)] += 1
        return 0

    def on_epoch_end(self, epoch, logs=None):
        report = {"epoch": epoch, "policy": "exclude_infeasible_ctc_before_loss; feasible-example mean",
                  "privacy": "PRIVATE recording identities; publish only anonymized summaries", "splits": {}}
        for split, values in self.counts.items():
            recordings, speakers = [], Counter()
            for index, count in sorted(values["excluded"].items()):
                sample = self.datasets[split].sample_idxs[index]
                fold = self.folds[sample["speaker"]]
                speakers[fold] += count
                recordings.append({"record_index": index, "fold": fold, "sample": sample_record(sample),
                                   "excluded_presentations": count, "baseline_infeasible": values["baseline"][index],
                                   "augmentation_induced": values["augmentation"][index]})
            excluded = sum(values["excluded"].values())
            report["splits"][split] = {"presentations": values["presentations"], "excluded_presentations": excluded,
                                      "feasible_presentations": values["presentations"] - excluded,
                                      "skipped_batches": values["skipped_batches"], "by_fold": dict(speakers),
                                      "recordings": recordings}
        write_json(self.output / f"epoch_{epoch:04d}.json", report)
        for split, values in report["splits"].items():
            if values["feasible_presentations"] == 0:
                raise ValueError(f"No CTC-feasible examples in {split} epoch {epoch}; refusing checkpoint selection")
