import tensorflow as tf
import tf_keras


def ctc_required_steps(label_data):
    labels = label_data[:, :-2]
    lengths = tf.cast(label_data[:, -2], tf.int32)
    repeated = tf.equal(labels[:, 1:], labels[:, :-1])
    valid_pairs = tf.sequence_mask(tf.maximum(lengths - 1, 0), tf.shape(labels)[1] - 1)
    return lengths + tf.reduce_sum(tf.cast(repeated & valid_pairs, tf.int32), axis=1)


def ctc_feasible_mask(label_data):
    return tf.cast(label_data[:, -1], tf.int32) >= ctc_required_steps(label_data)


@tf_keras.utils.register_keras_serializable(package="navir")
class BatchUnsqueezeCTCLoss(tf_keras.losses.Loss):
    def __init__(self, time_dim=8, blank_index=32, mask_infeasible=False, **kwargs):
        super().__init__(**kwargs)
        self.time_dim = time_dim
        self.blank_index = blank_index
        self.mask_infeasible = bool(mask_infeasible)

    def call(self, label_data, logits):
        batch_size = tf.shape(label_data)[0]
        if logits.shape.rank != 3:
            time_dim = tf.shape(logits)[0] // tf.maximum(batch_size, 1)
            logits = tf.reshape(logits, (batch_size, time_dim, tf.shape(logits)[-1]))
        labels = label_data[:, :-2]
        label_length = tf.cast(label_data[:, -2], tf.int32)
        logit_length = tf.cast(label_data[:, -1], tf.int32)

        def compute(selected):
            return tf.nn.ctc_loss(
                labels=tf.boolean_mask(labels, selected),
                logits=tf.boolean_mask(logits, selected),
                label_length=tf.boolean_mask(label_length, selected),
                logit_length=tf.boolean_mask(logit_length, selected),
                logits_time_major=False, blank_index=self.blank_index,
            )
        if not self.mask_infeasible:
            return compute(tf.ones([batch_size], tf.bool))
        feasible = ctc_feasible_mask(label_data)
        def masked_loss():
            losses = compute(feasible)
            return tf.scatter_nd(tf.cast(tf.where(feasible), tf.int32), losses, [batch_size])
        return tf.cond(tf.reduce_any(feasible), masked_loss,
                       lambda: tf.zeros([batch_size], logits.dtype))

    def get_config(self):
        config = {
            'time_dim': self.time_dim,
            'blank_index': self.blank_index,
            'mask_infeasible': self.mask_infeasible,
        }
        base_config = super().get_config()
        return {**base_config, **config}
