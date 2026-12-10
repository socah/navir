#!/usr/bin/env python
# ******************************************************************************
# Copyright 2020 Brainchip Holdings Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ******************************************************************************
"""
Layers blocks definitions.
"""
import numpy as np
import tf_keras as keras
import tensorflow as tf

from tf_keras.layers import (BatchNormalization, ReLU, Conv2D, DepthwiseConv2D, SeparableConv2D,
                             Dense, MaxPool2D, GlobalAvgPool2D, Conv2DTranspose, Conv3D, AveragePooling2D)
# from tf_keras.activations import swish, gelu
# from tf_keras.utils import register_keras_serializable
# from scipy.special import jacobi

# from quantizeml.layers import DepthwiseConv2DTranspose
# from .utils import get_params_by_version

from akida_models.layer_blocks import act_to_layer


def _add_custom_pooling_layer(x, pooling_type, pool_size, padding, layer_base_name):
    """Add a pooling layer in the graph.

    From an input tensor 'x', the function returns the output tensor after
    a pooling layer defined by 'pooling_type'.

    Args:
        x (tf.Tensor): the input tensor
        pooling_type (str): type of pooling among the following: 'max' or 'global_avg'.
        pool_size (int or tuple of 2 integers): factors by which to
            downscale (vertical, horizontal). (2, 2) will halve the input in
            both spatial dimension. If only one integer is specified, the same
            window length will be used for both dimensions.
        padding (str): one of "valid" or "same" (case-insensitive).
        layer_base_name (str): base name for the pooling layer.

    Returns:
        tf.Tensor: an output tensor after pooling
    """
    if pooling_type == 'max':
        return MaxPool2D(pool_size=pool_size,
                         padding=padding,
                         name=layer_base_name + '/maxpool')(x)
    elif pooling_type == 'avg':
        return AveragePooling2D(pool_size=pool_size,
                                padding=padding,
                                name=layer_base_name + '/avgpool')(x)
    elif pooling_type == 'global_avg':
        return GlobalAvgPool2D(name=layer_base_name + '/global_avg')(x)
    else:
        raise ValueError("'pooling_type' argument must be 'max', 'avg' or 'global_avg'.")


def custom_conv_block(inputs,
               filters,
               kernel_size,
               pooling=None,
               post_relu_gap=False,
               pool_size=(2, 2),
               add_batchnorm=False,
               relu_activation='ReLU3.75',
               **kwargs):
    """Adds a convolutional layer with optional layers in the following order:
    max pooling, batch normalization, activation.

    Args:
        inputs (tf.Tensor): input tensor of shape `(rows, cols, channels)`
        filters (int): the dimensionality of the output space
            (i.e. the number of output filters in the convolution).
        kernel_size (int or tuple of 2 integers): specifying the
            height and width of the 2D convolution kernel.
            Can be a single integer to specify the same value for
            all spatial dimensions.
        pooling (str, optional): add a pooling layer of type 'pooling' among the values 'max' or
            'global_avg', with pooling size set to pool_size. If 'None', no pooling will be added.
        post_relu_gap (bool, optional): when pooling is 'global_avg', indicates if the pooling comes
            before or after ReLU activation. Defaults to False.
        pool_size (int or tuple of 2 integers, optional): factors by which to downscale (vertical,
            horizontal). (2, 2) will halve the input in both spatial dimension. If only one integer
            is specified, the same window length will be used for both dimensions.
        add_batchnorm (bool, optional): add a BatchNormalization layer
        relu_activation (str, optional): the ReLU activation to add to the layer in the form 'ReLUx'
            where 'x' is the max_value to use. Set to False to disable activation. Defaults to
            'ReLU3.75'.
        **kwargs: arguments passed to the keras.Conv2D layer, such as
            strides, padding, use_bias, weight_regularizer, etc.

    Returns:
        tf.Tensor: output tensor of conv2D block.
    """
    if 'activation' in kwargs and kwargs['activation']:
        raise ValueError("Keyword argument 'activation' in conv_block must be None.")
    if 'dilation_rate' in kwargs and kwargs['dilation_rate'] not in [1, [1, 1], (1, 1)]:
        raise ValueError("Keyword argument 'dilation_rate' is not supported in conv_block.")

    conv_layer = Conv2D(filters, kernel_size, **kwargs)
    x = conv_layer(inputs)

    if pooling == 'max' or (pooling == 'global_avg' and not post_relu_gap):
        x = _add_custom_pooling_layer(x, pooling, pool_size, conv_layer.padding, conv_layer.name)

    if add_batchnorm:
        x = BatchNormalization(name=conv_layer.name + '/BN')(x)

    if relu_activation:
        x = act_to_layer(relu_activation, name=conv_layer.name + '/relu')(x)

    if post_relu_gap and pooling == 'global_avg':
        x = _add_custom_pooling_layer(x, pooling, pool_size, conv_layer.padding, conv_layer.name)
    return x