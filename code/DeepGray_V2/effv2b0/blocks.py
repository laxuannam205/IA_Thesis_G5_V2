# -*- coding: utf-8 -*-
"""Building blocks of EfficientNetV2: round_filters, round_repeats, SE, Fused-MBConv, MBConv.

Every block function takes a Keras tensor and returns a Keras tensor (Keras functional API).
Layer names follow the keras.applications convention so that weights can be loaded by name.
"""
import math

from deepgray.compat import L, keras
from .config import (BN_EPSILON, BN_MOMENTUM, DEPTH_COEFFICIENT, DEPTH_DIVISOR,
                     MIN_DEPTH, WIDTH_COEFFICIENT)


def round_filters(filters, width_coefficient=WIDTH_COEFFICIENT, min_depth=MIN_DEPTH,
                  depth_divisor=DEPTH_DIVISOR):
    """Rounds the channel count by the width coefficient (the standard function of the Keras EfficientNet).

    Args:
        filters: original channel count (before the coefficient).
        width_coefficient: width coefficient (B0 = 1.0).
        min_depth: minimum channel count.
        depth_divisor: the result is always divisible by this number.
    Returns:
        int: the rounded channel count. With coefficient 1.0 the values divisible by 8 are unchanged.
    """
    filters *= width_coefficient
    minimum_depth = min_depth or depth_divisor
    new_filters = max(minimum_depth,
                      int(filters + depth_divisor / 2) // depth_divisor * depth_divisor)
    return int(new_filters)


def round_repeats(repeats, depth_coefficient=DEPTH_COEFFICIENT):
    """Rounds the block repeat count by the depth coefficient (rounded up).

    Args:
        repeats: original repeat count of the stage.
        depth_coefficient: depth coefficient (B0 = 1.0).
    Returns:
        int: repeat count after the coefficient.
    """
    return int(math.ceil(depth_coefficient * repeats))


def conv_kernel_initializer():
    """Creates ONE new kernel initializer: VarianceScaling(2.0, fan_out, truncated_normal).

    A new one is needed for every layer. In Keras 3, sharing one initializer object between
    layers of the same shape gives identical weights.
    """
    return keras.initializers.VarianceScaling(
        scale=2.0, mode="fan_out", distribution="truncated_normal")


def _bn(x, bn_momentum, name):
    """BatchNormalization (axis=-1, epsilon=1e-3) with the given momentum."""
    return L.BatchNormalization(axis=-1, momentum=bn_momentum, epsilon=BN_EPSILON,
                                name=name)(x)


def se_module(x, expanded_filters, se_filters, activation, name):
    """Squeeze-and-Excitation.

    GAP (keeping dims) -> Conv 1x1 (se_filters, activation, with bias)
    -> Conv 1x1 (expanded_filters, sigmoid, with bias) -> multiplied with the feature map.

    Args:
        x: tensor (N, H, W, expanded_filters).
        expanded_filters: channels of x (also the output channels of the SE branch).
        se_filters: bottleneck channels, computed from the INPUT channels of the block:
            max(1, int(input_filters * se_ratio)), not from the expanded channels.
        activation: activation name of the first Conv (swish).
        name: layer-name prefix, e.g. "block4a_".
    Returns:
        tensor (N, H, W, expanded_filters), same shape as x.
    """
    se = L.GlobalAveragePooling2D(keepdims=True, name=name + "se_squeeze")(x)
    se = L.Conv2D(se_filters, 1, padding="same", activation=activation,
                  kernel_initializer=conv_kernel_initializer(),
                  name=name + "se_reduce")(se)
    se = L.Conv2D(expanded_filters, 1, padding="same", activation="sigmoid",
                  kernel_initializer=conv_kernel_initializer(),
                  name=name + "se_expand")(se)
    return L.Multiply(name=name + "se_excite")([x, se])


def _residual(x, inputs, drop_rate, name):
    """Stochastic Depth then the residual sum: Dropout(noise_shape=(None,1,1,1)) + Add.

    The Dropout layer is inserted only when drop_rate > 0 (like the official Keras version).
    """
    if drop_rate and drop_rate > 0:
        x = L.Dropout(drop_rate, noise_shape=(None, 1, 1, 1), name=name + "drop")(x)
    return L.Add(name=name + "add")([x, inputs])


def fused_mbconv_block(inputs, input_filters, output_filters, expand_ratio=1,
                       kernel_size=3, strides=1, se_ratio=0.0,
                       bn_momentum=BN_MOMENTUM, activation="swish",
                       drop_rate=0.0, name="block1a_"):
    """Fused-MBConv block (a k x k conv replaces expand 1x1 + depthwise).

    Steps:
      1. expand_ratio != 1: Conv kxk (stride) to input_filters*expand_ratio + BN + swish.
      2. (SE only when 0 < se_ratio <= 1; B0 uses no SE in this block.)
      3. Project: expand_ratio != 1 -> Conv 1x1 stride 1 + BN (no activation);
         expand_ratio == 1 -> Conv kxk (stride) + BN + swish.
      4. stride == 1 and input_filters == output_filters: Dropout + residual sum.

    Args:
        inputs: tensor (N, H, W, input_filters).
        drop_rate: branch-drop probability (stochastic depth) of this block.
        name: layer-name prefix, e.g. "block2a_".
    Returns:
        tensor (N, H/strides, W/strides, output_filters).
    """
    filters = input_filters * expand_ratio
    if expand_ratio != 1:
        x = L.Conv2D(filters, kernel_size, strides=strides, padding="same", use_bias=False,
                     kernel_initializer=conv_kernel_initializer(),
                     name=name + "expand_conv")(inputs)
        x = _bn(x, bn_momentum, name + "expand_bn")
        x = L.Activation(activation, name=name + "expand_activation")(x)
    else:
        x = inputs

    if 0 < se_ratio <= 1:
        x = se_module(x, filters, max(1, int(input_filters * se_ratio)), activation, name)

    x = L.Conv2D(output_filters,
                 kernel_size=1 if expand_ratio != 1 else kernel_size,
                 strides=1 if expand_ratio != 1 else strides,
                 padding="same", use_bias=False,
                 kernel_initializer=conv_kernel_initializer(),
                 name=name + "project_conv")(x)
    x = _bn(x, bn_momentum, name + "project_bn")
    if expand_ratio == 1:
        x = L.Activation(activation, name=name + "project_activation")(x)

    if strides == 1 and input_filters == output_filters:
        x = _residual(x, inputs, drop_rate, name)
    return x


def mbconv_block(inputs, input_filters, output_filters, expand_ratio=1,
                 kernel_size=3, strides=1, se_ratio=0.0,
                 bn_momentum=BN_MOMENTUM, activation="swish",
                 drop_rate=0.0, name="block4a_"):
    """MBConv block (expand 1x1 -> depthwise kxk -> SE -> project 1x1).

    Steps:
      1. expand_ratio != 1: Conv 1x1 to input_filters*expand_ratio + BN + swish.
      2. DepthwiseConv kxk (stride) + BN + swish.
      3. SE (if 0 < se_ratio <= 1), bottleneck channels max(1, int(input_filters*se_ratio)).
      4. Project: Conv 1x1 to output_filters + BN (no activation).
      5. stride == 1 and input_filters == output_filters: Dropout + residual sum.

    Args:
        inputs: tensor (N, H, W, input_filters).
        drop_rate: branch-drop probability (stochastic depth) of this block.
        name: layer-name prefix, e.g. "block5c_".
    Returns:
        tensor (N, H/strides, W/strides, output_filters).
    """
    filters = input_filters * expand_ratio
    if expand_ratio != 1:
        x = L.Conv2D(filters, 1, strides=1, padding="same", use_bias=False,
                     kernel_initializer=conv_kernel_initializer(),
                     name=name + "expand_conv")(inputs)
        x = _bn(x, bn_momentum, name + "expand_bn")
        x = L.Activation(activation, name=name + "expand_activation")(x)
    else:
        x = inputs

    x = L.DepthwiseConv2D(kernel_size, strides=strides, padding="same", use_bias=False,
                          depthwise_initializer=conv_kernel_initializer(),
                          name=name + "dwconv2")(x)
    x = _bn(x, bn_momentum, name + "bn")
    x = L.Activation(activation, name=name + "activation")(x)

    if 0 < se_ratio <= 1:
        x = se_module(x, filters, max(1, int(input_filters * se_ratio)), activation, name)

    x = L.Conv2D(output_filters, 1, strides=1, padding="same", use_bias=False,
                 kernel_initializer=conv_kernel_initializer(),
                 name=name + "project_conv")(x)
    x = _bn(x, bn_momentum, name + "project_bn")

    if strides == 1 and input_filters == output_filters:
        x = _residual(x, inputs, drop_rate, name)
    return x
