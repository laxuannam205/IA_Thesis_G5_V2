# -*- coding: utf-8 -*-
"""effv2b0: the CNN of step ⑦ = EfficientNetV2-B0 built from basic Keras layers (TensorFlow / Keras), ImageNet weights copied layer by layer by name.

    config      architecture constants (stage table, BatchNorm, input size) and the expected values of the checks
    blocks      Fused-MBConv, MBConv, Squeeze-and-Excitation, round_filters / round_repeats
    backbone    build_efficientnetv2b0_backbone, load_imagenet_weights (copy by layer name, shape check), set_trainable (freeze / unfreeze,
                BatchNorm always frozen), print_compact_summary
    checks      run_all_checks(): 9 checks (parameter count, block count, shapes, numerical equivalence with keras.applications, preprocessing,
                set_trainable, quick overfit, mixed precision, save / load); the notebook runs the first 3 before training
    train       ⑦: build_model (backbone + head GAP → Dropout → Dense softmax), two-phase train (phase 1 head only, phase 2 unfrozen from block6a;
                balanced class weight, label smoothing, early stopping on the macro-F1 of the selection split, best epoch restored)

The image input (deepgray/image_loader.py), steps ⑧ ⑨ (deepgray/evaluate.py) and the Keras compatibility layer (deepgray/compat.py) are shared by
every CNN, so they live in the deepgray/ package.
"""
from .backbone import (WeightMismatchError, build_efficientnetv2b0_backbone, copy_weights_by_name, load_imagenet_weights,
                       print_compact_summary, set_trainable)
from .checks import run_all_checks
from . import train

__all__ = ["WeightMismatchError", "build_efficientnetv2b0_backbone", "copy_weights_by_name", "load_imagenet_weights",
           "print_compact_summary", "set_trainable", "run_all_checks", "train"]
