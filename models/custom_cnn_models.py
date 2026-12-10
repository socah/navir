"""Akida-compatible model blocks used by the published NAVIR architecture."""

from akida_models.layer_blocks import dense_block
from akida_models.utils import get_params_by_version
from tf_keras import Model
from tf_keras.layers import Dropout, Input, Rescaling

from utils.custom_layer_blocks import custom_conv_block


def custom_video_encoder(
    input_shape=(12, 1, 128),
    input_scaling=None,
    out_dim=128,
    add_batchnorm=True,
    alpha=1.0,
):
    """Build the paper's clip-level temporal video encoder.

    The first spatial axis represents time and the second is a singleton. The
    global pooling layer produces one embedding for each overlapping clip.
    """
    features = Input(shape=input_shape, name="input")
    scale, offset = (1, 0) if input_scaling is None else input_scaling
    x = Rescaling(1.0 / scale, offset, name="rescaling")(features)
    _, post_relu_gap, relu_activation = get_params_by_version()

    for index, filters in enumerate((64, 96, 128)):
        x = custom_conv_block(
            x,
            filters=int(filters * alpha),
            kernel_size=(3, 3),
            padding="same",
            name=f"video_conv_{index}",
            pooling="global_avg" if index == 2 else None,
            use_bias=False,
            relu_activation=relu_activation,
            post_relu_gap=post_relu_gap if index == 2 else False,
            add_batchnorm=add_batchnorm,
        )

    x = Dropout(0.03, name="video_dropout")(x)
    x = dense_block(
        x,
        units=out_dim,
        name="video_dense",
        use_bias=False,
        relu_activation=relu_activation,
        add_batchnorm=add_batchnorm,
    )
    return Model(features, x, name="video_encoder_cnn")
