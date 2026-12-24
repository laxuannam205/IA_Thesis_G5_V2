# -*- coding: utf-8 -*-
"""EfficientNetV2-B0 backbone implemented from basic Keras layers.

keras.applications is NOT used to BUILD the model. keras.applications is only called to obtain the
ImageNet weights (load_imagenet_weights) and in the checks (checks.py).

Important convention when attaching the backbone to a larger model
-------------------------------------------------------------------
Always call `backbone(x, training=False)`. Every BatchNormalization then runs in inference
mode (using the ImageNet moving mean/var) and the stochastic-depth Dropout is switched off.
If Keras is left to pass training=True during fit, BN would update its statistics from small
batches and spoil the pre-trained weights.
"""
import os
import re

from .compat import IS_KERAS3, KERAS_VERSION, L, count_params_split, ensure_channels_last, keras
from .blocks import fused_mbconv_block, mbconv_block, round_filters, round_repeats
from .config import (ACTIVATION, BLOCKS_ARGS, BN_EPSILON, BN_MOMENTUM, DEFAULT_DROP_CONNECT_RATE,
                     DEFAULT_INPUT_SHAPE, IMAGENET_MEAN, IMAGENET_STD, INPUT_RANGES,
                     NUM_CLASSES, TOP_FILTERS)
from .blocks import conv_kernel_initializer

_RE_BLOCK = re.compile(r"^block(\d+)([a-z])_")


class WeightMismatchError(ValueError):
    """The self-built model and the keras.applications model do not match in layer names or weight shapes."""


# =====================================================================================
# Building the backbone
# =====================================================================================
def build_efficientnetv2b0_backbone(input_shape=DEFAULT_INPUT_SHAPE, weights="imagenet",
                                    include_preprocessing=True, input_range="0_1",
                                    pooling=None, drop_connect_rate=DEFAULT_DROP_CONNECT_RATE,
                                    name="effv2b0_backbone"):
    """Build the EfficientNetV2-B0 backbone (without a classification head).

    Args:
        input_shape: (H, W, 3). Default (512, 512, 3). H and W should be divisible by 32.
        weights: "imagenet" (download/copy the ImageNet weights), None (random initialization),
            or the path of a weights file (.weights.h5 / .h5) saved from this very architecture.
        include_preprocessing: True -> preprocessing is inside the model (see input_range).
            False -> no preprocessing, the input is fed straight into the stem.
        input_range: "0_1" or "0_255", the input scale that the model EXPECTS when
            include_preprocessing=True.
            - "0_255": Rescaling(1/255) then Normalization (same as keras.applications).
            - "0_1": Normalization only (Rescaling is dropped so that we do not divide by 255 twice).
            DeepGray data is already in [0, 1], so the default is "0_1".
        pooling: None (the output is a 4D feature map), "avg" or "max" (2D output, 1280 elements).
        drop_connect_rate: maximum stochastic-depth rate. Block number b (counted from 0) has rate
            drop_connect_rate * b / total_number_of_blocks.
        name: model name.

    Returns:
        keras.Model: input (None, H, W, 3), output (None, H/32, W/32, 1280)
        (or (None, 1280) when pooling is used). A 512x512 image -> (None, 16, 16, 1280).

    Note: when attached to a larger model you must call `backbone(x, training=False)`.
    """
    ensure_channels_last()
    input_shape = tuple(input_shape)
    if len(input_shape) != 3:
        raise ValueError(f"input_shape must be (H, W, C), got {input_shape}")
    if input_range not in INPUT_RANGES:
        raise ValueError(f"input_range must be one of {INPUT_RANGES}, got {input_range!r}")
    if pooling not in (None, "avg", "max"):
        raise ValueError(f"pooling must be None, 'avg' or 'max', got {pooling!r}")
    if not 0.0 <= drop_connect_rate < 1.0:
        raise ValueError(f"drop_connect_rate must be in [0, 1), got {drop_connect_rate}")
    if (include_preprocessing or weights == "imagenet") and input_shape[-1] != 3:
        raise ValueError("ImageNet preprocessing and ImageNet weights require a 3-channel input.")
    if isinstance(weights, str) and weights != "imagenet" and not os.path.isfile(weights):
        raise FileNotFoundError(f"Weights file not found: {weights}")
    if not (weights is None or isinstance(weights, str)):
        raise ValueError("weights must be 'imagenet', None or a file path.")

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = inputs

    # ---- Built-in preprocessing --------------------------------------------------
    if include_preprocessing:
        if input_range == "0_255":
            x = L.Rescaling(scale=1.0 / 255, name="rescaling")(x)
        x = L.Normalization(axis=-1, mean=list(IMAGENET_MEAN),
                            variance=[s ** 2 for s in IMAGENET_STD], name="normalization")(x)

    # ---- Stem: Conv 3x3 stride 2 + BN + swish ------------------------------------
    stem_filters = round_filters(BLOCKS_ARGS[0]["input_filters"])
    x = L.Conv2D(stem_filters, 3, strides=2, padding="same", use_bias=False,
                 kernel_initializer=conv_kernel_initializer(), name="stem_conv")(x)
    x = L.BatchNormalization(axis=-1, momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name="stem_bn")(x)
    x = L.Activation(ACTIVATION, name="stem_activation")(x)

    # ---- 6 stages, 21 blocks in total --------------------------------------------
    total_blocks = float(sum(a["num_repeat"] for a in BLOCKS_ARGS))
    b = 0
    for i, args in enumerate(BLOCKS_ARGS):
        in_f = round_filters(args["input_filters"])
        out_f = round_filters(args["output_filters"])
        strides = args["strides"]
        block_fn = {"fused": fused_mbconv_block, "mbconv": mbconv_block}[args["conv_type"]]
        for j in range(round_repeats(args["num_repeat"])):
            if j > 0:  # the stride and the change of channel count happen only in the first block of a stage
                strides = 1
                in_f = out_f
            x = block_fn(x, input_filters=in_f, output_filters=out_f,
                         expand_ratio=args["expand_ratio"], kernel_size=args["kernel_size"],
                         strides=strides, se_ratio=args["se_ratio"], bn_momentum=BN_MOMENTUM,
                         activation=ACTIVATION, drop_rate=drop_connect_rate * b / total_blocks,
                         name=f"block{i + 1}{chr(j + 97)}_")
            b += 1

    # ---- Backbone head: 1x1 Conv -> 1280 channels + BN + swish -------------------
    x = L.Conv2D(round_filters(TOP_FILTERS), 1, strides=1, padding="same", use_bias=False,
                 kernel_initializer=conv_kernel_initializer(), name="top_conv")(x)
    x = L.BatchNormalization(axis=-1, momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name="top_bn")(x)
    x = L.Activation(ACTIVATION, name="top_activation")(x)
    if pooling == "avg":
        x = L.GlobalAveragePooling2D(name="avg_pool")(x)
    elif pooling == "max":
        x = L.GlobalMaxPooling2D(name="max_pool")(x)

    model = keras.Model(inputs, x, name=name)

    if weights == "imagenet":
        load_imagenet_weights(model)
    elif weights is not None:
        model.load_weights(weights)
    return model


# =====================================================================================
# Loading ImageNet weights (copied by layer name, strictly checked)
# =====================================================================================
def _layers_with_weights(model):
    """Dict {layer name: layer} of the layers that have weights (Conv, BN, Dense, ...)."""
    return {layer.name: layer for layer in model.layers if layer.weights}


def _shapes(layer):
    return [tuple(int(d) for d in w.shape) for w in layer.weights]


def copy_weights_by_name(src, dst):
    """Copy the weights of each layer from model `src` to `dst`, matching by layer NAME.

    Everything is checked before copying: the sets of names of layers with weights must be identical,
    with the same layer type, the same number of weights and the same shapes. If anything is wrong
    an error is raised and NOTHING is copied.

    Args:
        src: source model (for example keras.applications.EfficientNetV2B0).
        dst: destination model (the self-built backbone).
    Raises:
        WeightMismatchError: lists the missing/extra layers or the shape differences.
    """
    s, d = _layers_with_weights(src), _layers_with_weights(dst)
    errors = []
    missing = sorted(set(s) - set(d))
    extra = sorted(set(d) - set(s))
    if missing:
        errors.append(f"{len(missing)} layers exist in the source but are missing from your model: {missing[:8]}"
                      + (" ..." if len(missing) > 8 else ""))
    if extra:
        errors.append(f"{len(extra)} layers exist in your model but not in the source: {extra[:8]}"
                      + (" ..." if len(extra) > 8 else ""))
    for name in sorted(set(s) & set(d)):
        if type(s[name]).__name__ != type(d[name]).__name__:
            errors.append(f"layer '{name}': different type ({type(s[name]).__name__} vs {type(d[name]).__name__})")
        elif _shapes(s[name]) != _shapes(d[name]):
            errors.append(f"layer '{name}': different weight shapes ({_shapes(s[name])} vs {_shapes(d[name])})")
    if errors:
        raise WeightMismatchError(
            "Cannot load the weights because the architectures do not match:\n  - " + "\n  - ".join(errors)
            + "\nHint: pass the plain backbone (not a model that already has a head attached).")
    for name, layer in s.items():
        d[name].set_weights(layer.get_weights())
    return len(s)


def load_imagenet_weights(my_model, weights="imagenet"):
    """Load the ImageNet weights into the self-built backbone.

    Builds keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet") with the
    same input_shape and copies the weights layer by layer by name (see copy_weights_by_name).
    Name/shape mismatches are reported clearly and stop the process immediately.

    Args:
        my_model: backbone created by build_efficientnetv2b0_backbone (not a model with a head).
        weights: "imagenet" (Keras downloads the file efficientnetv2-b0_notop.h5 from
            storage.googleapis.com) or the path of that file downloaded by hand. Use a path when the
            environment has no network or the network blocks storage.googleapis.com.
    Returns:
        my_model itself (now with the ImageNet weights).
    """
    in_shape = tuple(my_model.input_shape[1:])
    if in_shape[-1] != 3:
        raise ValueError(f"ImageNet weights require 3 input channels, the model has {in_shape[-1]}.")
    ref = keras.applications.EfficientNetV2B0(include_top=False, weights=weights,
                                              input_shape=in_shape)
    copy_weights_by_name(ref, my_model)
    return my_model


# =====================================================================================
# Multi-scale feature extraction
# =====================================================================================
def get_feature_extractor(model, layers=("block3b_add", "block5e_add", "top_activation")):
    """Create a multi-output model that returns the feature maps of the chosen layers.

    The returned model shares layers (and weights) with `model`.

    Args:
        model: backbone from build_efficientnetv2b0_backbone.
        layers: names of the layers whose outputs are wanted. For a 512x512 image the defaults give
            (64, 64, 48), (32, 32, 112), (16, 16, 1280).
    Returns:
        keras.Model: same input as `model`, outputs are a list of tensors in the order of `layers`.
    """
    available = {l.name for l in model.layers}
    missing = [n for n in layers if n not in available]
    if missing:
        raise ValueError(f"Layers {missing} are not in the model. Examples of valid names: "
                         f"{sorted(n for n in available if n.endswith('_add'))[:5]} ...")
    outputs = [model.get_layer(n).output for n in layers]
    return keras.Model(inputs=model.inputs, outputs=outputs, name=model.name + "_features")


def stage_output_layer_names(model):
    """Layer names for the output of the stem and of each stage (7 names: stem, stage1 ... stage6).

    Used to build the shape table after each stage. For a 512x512 image the side lengths are
    256, 256, 128, 64, 32, 32, 16.
    """
    available = {l.name for l in model.layers}
    names = ["stem_activation"]
    for i, args in enumerate(BLOCKS_ARGS):
        prefix = f"block{i + 1}{chr(96 + round_repeats(args['num_repeat']))}_"
        for suffix in ("add", "project_activation", "project_bn"):
            if prefix + suffix in available:
                names.append(prefix + suffix)
                break
        else:
            raise ValueError(f"Output of stage {i + 1} not found (prefix {prefix}).")
    return names


# =====================================================================================
# Freezing / unfreezing
# =====================================================================================
def _sort_keys(model):
    """Sort key (group, index) of every layer in the execution order of the backbone.

    group: stem/preprocessing = (0, 0); block blockNx = (N, character code of x); top and pooling = (99, 0).
    The index is the position in model.layers, used to order the layers of the same block.
    """
    keys = []
    for i, layer in enumerate(model.layers):
        m = _RE_BLOCK.match(layer.name)
        if m:
            group = (int(m.group(1)), ord(m.group(2)))
        elif layer.name.startswith("top_") or layer.name in ("avg_pool", "max_pool"):
            group = (99, 0)
        else:
            group = (0, 0)
        keys.append((group, i))
    return keys


def _find_start_point(model, keys, target):
    """Find the sort key of the point from which to unfreeze, given `target` (a layer name, 'blockN' or 'blockNx')."""
    names = [l.name for l in model.layers]
    if target in names:
        return keys[names.index(target)]
    m = re.fullmatch(r"block(\d+)([a-z]?)", target)
    if m:
        pattern = re.compile(rf"^block{m.group(1)}{m.group(2) or '[a-z]'}_")
        candidates = [keys[i] for i, n in enumerate(names) if pattern.match(n)]
        if candidates:
            return min(candidates)
    raise ValueError(
        f"Start point '{target}' not found. Use a layer name (e.g. 'top_conv'), "
        "'blockN' (e.g. 'block6') or 'blockNx' (e.g. 'block6a').")


def set_trainable(model, mode, verbose=True):
    """Freeze / unfreeze the backbone. Every BatchNormalization layer is ALWAYS frozen.

    Args:
        model: the backbone (or feature extractor) to adjust. If the backbone is already inside a larger
            model, still pass the backbone here; the outer head is not affected.
        mode:
            "freeze_all": freeze everything.
            "unfreeze_all": unfreeze every layer except BatchNormalization.
            "unfreeze_from:<x>": freeze every layer before <x>, unfreeze the layers from <x> onwards
                (except BN). <x> is a layer name ("top_conv"), "blockN" ("block6": from the first block of
                stage 6) or "blockNx" ("block6a", "block5a").
        verbose: print the number of trainable / non-trainable parameters.
    Returns:
        dict {"trainable": int, "non_trainable": int}.

    Note: after changing the trainable flags you must call model.compile() again for the change to take
    effect in training.
    """
    keys = _sort_keys(model)
    if mode == "freeze_all":
        start_point = None
    elif mode == "unfreeze_all":
        start_point = ((0, 0), 0)
    elif isinstance(mode, str) and mode.startswith("unfreeze_from:"):
        start_point = _find_start_point(model, keys, mode.split(":", 1)[1].strip())
    else:
        raise ValueError(f"Invalid mode: {mode!r}. Use 'freeze_all', 'unfreeze_all' "
                         "or 'unfreeze_from:<layer name | blockN>'.")

    # Set the flag at model level first (it propagates to every sub-layer), then adjust each layer.
    model.trainable = start_point is not None
    for layer, k in zip(model.layers, keys):
        unfrozen = (start_point is not None and k >= start_point
                    and not isinstance(layer, L.BatchNormalization))
        layer.trainable = bool(unfrozen)

    trainable, non_trainable = count_params_split(model)
    if verbose:
        print(f"[set_trainable] mode={mode!r}: trainable={trainable:,} | "
              f"non-trainable={non_trainable:,} | total={trainable + non_trainable:,}")
    return {"trainable": trainable, "non_trainable": non_trainable}


# =====================================================================================
# Placeholder head for checks
# =====================================================================================
def attach_head_placeholder(backbone, num_classes=NUM_CLASSES, dropout=0.2):
    """Attach a TEMPORARY head (GAP -> Dropout -> Dense softmax float32) to run the checks.

    The real head is designed by the user.

    The backbone is called with training=False so BN is always in inference mode.

    Args:
        backbone: result of build_efficientnetv2b0_backbone.
        num_classes: number of classes.
        dropout: Dropout rate of the temporary head.
    Returns:
        keras.Model: input (None, H, W, 3), softmax output (None, num_classes), dtype float32.
    """
    inputs = keras.Input(shape=tuple(backbone.input_shape[1:]), name="image")
    x = backbone(inputs, training=False)
    if len(backbone.output_shape) == 4:  # the backbone has no pooling
        x = L.GlobalAveragePooling2D(name="head_gap")(x)
    x = L.Dropout(dropout, name="head_dropout")(x)
    outputs = L.Dense(num_classes, activation="softmax", dtype="float32", name="head_softmax")(x)
    return keras.Model(inputs, outputs, name=backbone.name + "_with_placeholder_head")


# =====================================================================================
# Compact summary
# =====================================================================================
def _group_of_layer(name):
    m = _RE_BLOCK.match(name)
    if m:
        return f"stage{m.group(1)}"
    if name.startswith("stem_"):
        return "stem"
    if name.startswith("top_") or name in ("avg_pool", "max_pool"):
        return "top"
    return "input/preproc"


def summarize_by_group(model):
    """Summary figures of the backbone by group (input/preproc, stem, stage1..6, top).

    Returns:
        list of dicts, each with: "group", "num_blocks" (0 if it is not a stage), "output_shape"
        (tuple, the last output of the group) and "params" (total parameters of the group).
    """
    groups = {}
    for layer in model.layers:
        groups.setdefault(_group_of_layer(layer.name), []).append(layer)
    stage_outputs = stage_output_layer_names(model)

    def last_layer(group_name, layers_):
        if group_name == "input/preproc":
            return layers_[-1]
        if group_name == "stem":
            return model.get_layer(stage_outputs[0])
        if group_name == "top":
            return layers_[-1]
        return model.get_layer(stage_outputs[int(group_name[5:])])

    rows = []
    for group_name, layers_in_group in groups.items():
        rows.append({
            "group": group_name,
            "num_blocks": len({_RE_BLOCK.match(l.name).group(0) for l in layers_in_group if _RE_BLOCK.match(l.name)}),
            "output_shape": tuple(last_layer(group_name, layers_in_group).output.shape),
            "params": sum(l.count_params() for l in layers_in_group),
        })
    return rows


def print_compact_summary(model):
    """Print a compact summary table by group (input, stem, stage1..6, top) instead of model.summary().

    Each row: group, number of blocks, output shape at the end of the group, number of parameters. The table ends with the total number of parameters.
    """
    print(f"Model: {model.name} | Keras {KERAS_VERSION} ({'Keras 3' if IS_KERAS3 else 'Keras 2'})")
    print(f"{'group':<14}{'blocks':>8}  {'output shape':<22}{'parameters':>12}")
    print("-" * 58)
    for h in summarize_by_group(model):
        print(f"{h['group']:<14}{(h['num_blocks'] or '-'):>8}  {str(h['output_shape']):<22}{h['params']:>12,}")
    print("-" * 58)
    trainable, non_trainable = count_params_split(model)
    print(f"{'Total':<14}{'':>8}  {'':<22}{model.count_params():>12,}")
    print(f"trainable={trainable:,} | non-trainable={non_trainable:,}")
