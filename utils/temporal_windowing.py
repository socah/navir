"""Label-independent complete-window and minimal padded-tail geometry."""


def window_geometry(frames, width, stride, tail_padding=False):
    if frames <= 0 or width <= 0 or stride <= 0:
        raise ValueError("Frames, window width and stride must be positive")
    if tail_padding:
        windows = 1 + (max(frames - width, 0) + stride - 1) // stride
        return windows, width + (windows - 1) * stride - frames
    return max(0, 1 + (frames - width) // stride), 0


def tf_window_geometry(frames, width, stride, tail_padding=False):
    import tensorflow as tf
    frames = tf.cast(frames, tf.int32)
    tf.debugging.assert_positive(frames, message="Recording has no video frames")
    if tail_padding:
        windows = 1 + (tf.maximum(frames - width, 0) + stride - 1) // stride
        return windows, width + (windows - 1) * stride - frames
    return tf.maximum(0, 1 + (frames - width) // stride), tf.constant(0, tf.int32)


def frame_video(video, width, stride, tail_padding=False):
    import tensorflow as tf
    _, padding = tf_window_geometry(tf.shape(video)[0], width, stride, tail_padding)
    if tail_padding:
        video = tf.concat([video, tf.repeat(video[-1:], padding, axis=0)], axis=0)
    return tf.signal.frame(video, width, stride, axis=0)
