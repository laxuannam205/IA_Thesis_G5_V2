# -*- coding: utf-8 -*-
"""EfficientNetV2 building blocks: round_filters, round_repeats, SE, Fused-MBConv, MBConv.

Every block function takes a Keras tensor and returns a Keras tensor (Keras functional API).
Layer names follow the convention of keras.applications so that weights can be loaded by name.
"""
import math

from .compat import L, keras
from .config import (BN_EPSILON, BN_MOMENTUM, DEPTH_COEFFICIENT, DEPTH_DIVISOR,
                     MIN_DEPTH, WIDTH_COEFFICIENT)


def round_filters(filters, width_coefficient=WIDTH_COEFFICIENT, min_depth=MIN_DEPTH,
                  depth_divisor=DEPTH_DIVISOR):
    """Round the number of channels according to the width coefficient (the standard EfficientNet function of the Keras version).

    Args:
        filters: original number of channels (before multiplying by the coefficient).
        width_coefficient: width coefficient (B0 = 1.0).
        min_depth: minimum number of channels.
        depth_divisor: the result is always divisible by this number.
    Returns:
        int: number of channels after rounding. With coefficient 1.0 the values divisible by 8 are kept.
    """
    filters *= width_coefficient
    minimum_depth = min_depth or depth_divisor
    new_filters = max(minimum_depth,
                      int(filters + depth_divisor / 2) // depth_divisor * depth_divisor)
    return int(new_filters)


def round_repeats(repeats, depth_coefficient=DEPTH_COEFFICIENT):
    """Round the number of block repeats according to the depth coefficient (rounded up).

    Args:
        repeats: original number of repeats of the stage.
        depth_coefficient: depth coefficient (B0 = 1.0).
    Returns:
        int: number of repeats after multiplying by the coefficient.
    """
    return int(math.ceil(depth_coefficient * repeats))


def conv_kernel_initializer():
    """Create ONE new kernel initializer: VarianceScaling(2.0, fan_out, truncated_normal).

    A new one must be created for every layer. In Keras 3, sharing a single initializer object
    among several layers of the same shape yields identical weights.
    """
    return keras.initializers.VarianceScaling(
        scale=2.0, mode="fan_out", distribution="truncated_normal")


def _bn(x, bn_momentum, name):
    """BatchNormalization (axis=-1, epsilon=1e-3) with the given momentum."""
    return L.BatchNormalization(axis=-1, momentum=bn_momentum, epsilon=BN_EPSILON,
                                name=name)(x)


def se_module(x, expanded_filters, se_filters, activation, name):
    """Squeeze-and-Excitation.

    GAP (keep dims) -> Conv 1x1 (se_filters, activation, with bias)
    -> Conv 1x1 (expanded_filters, sigmoid, with bias) -> multiply with the feature map.

    Args:
        x: tensor (N, H, W, expanded_filters).
        expanded_filters: number of channels of x (also the number of output channels of the SE branch).
        se_filters: number of bottleneck channels, computed from the INPUT channels of the block:
            max(1, int(input_filters * se_ratio)), not from the expanded channels.
        activation: name of the activation function of the first Conv (swish).
        name: layer-name prefix, for example "block4a_".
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
    """Stochastic Depth then the residual addition: Dropout(noise_shape=(None,1,1,1)) + Add.

    The Dropout layer is only inserted when drop_rate > 0 (same as the official Keras model).
    """
    if drop_rate and drop_rate > 0:
        x = L.Dropout(drop_rate, noise_shape=(None, 1, 1, 1), name=name + "drop")(x)
    return L.Add(name=name + "add")([x, inputs])


def fused_mbconv_block(inputs, input_filters, output_filters, expand_ratio=1,
                       kernel_size=3, strides=1, se_ratio=0.0,
                       bn_momentum=BN_MOMENTUM, activation="swish",
                       drop_rate=0.0, name="block1a_"):
    """Fused-MBConv block (a k x k conv in place of the 1x1 expansion + depthwise).

    Steps:
      1. expand_ratio != 1: k x k Conv (stride) up to input_filters*expand_ratio + BN + swish.
      2. (SE only runs when 0 < se_ratio <= 1; B0 does not use SE in this block.)
      3. Project: expand_ratio != 1 -> 1x1 Conv stride 1 + BN (no activation);
         expand_ratio == 1 -> k x k Conv (stride) + BN + swish.
      4. stride == 1 and input_filters == output_filters: Dropout + residual addition.

    Args:
        inputs: tensor (N, H, W, input_filters).
        drop_rate: probability of dropping the branch (stochastic depth) of this block.
        name: layer-name prefix, for example "block2a_".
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
    """MBConv block (1x1 expansion -> k x k depthwise -> SE -> 1x1 projection).

    Steps:
      1. expand_ratio != 1: 1x1 Conv up to input_filters*expand_ratio + BN + swish.
      2. k x k DepthwiseConv (stride) + BN + swish.
      3. SE (if 0 < se_ratio <= 1), bottleneck channels max(1, int(input_filters*se_ratio)).
      4. Project: 1x1 Conv down to output_filters + BN (no activation).
      5. stride == 1 and input_filters == output_filters: Dropout + residual addition.

    Args:
        inputs: tensor (N, H, W, input_filters).
        drop_rate: probability of dropping the branch (stochastic depth) of this block.
        name: layer-name prefix, for example "block5c_".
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
