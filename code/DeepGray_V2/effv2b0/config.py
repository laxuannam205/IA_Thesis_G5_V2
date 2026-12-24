# -*- coding: utf-8 -*-
"""EfficientNetV2-B0 configuration: global hyper-parameters and the stage table.

Values taken from the official Keras version (keras.applications.efficientnet_v2) so that the
ImageNet weights can be loaded. The stage table is a list of dicts, one dict per stage.
"""

# ---- Project settings -------------------------------------------------------------
SEED = 42
NUM_CLASSES = 8                    # trojan, worm, backdoor, dropper, ransomware, downloader, virus, benign
DEFAULT_INPUT_SHAPE = (512, 512, 3)  # DeepGray grayscale image 512x512, replicated to 3 channels
DEFAULT_DROP_CONNECT_RATE = 0.2

# ---- Global hyper-parameters (B0: coefficients 1.0) ---------------------------------------
WIDTH_COEFFICIENT = 1.0
DEPTH_COEFFICIENT = 1.0
DEPTH_DIVISOR = 8
MIN_DEPTH = 8
BN_MOMENTUM = 0.9
BN_EPSILON = 1e-3
ACTIVATION = "swish"
TOP_FILTERS = 1280                 # channels of the final 1x1 Conv of the backbone (before round_filters)

# ---- Built-in ImageNet preprocessing ------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_RANGES = ("0_1", "0_255")

# ---- Stage table (values before round_filters / round_repeats) -----------------
# conv_type: "fused" = Fused-MBConv, "mbconv" = MBConv (depthwise + SE)
BLOCKS_ARGS = [
    {"kernel_size": 3, "num_repeat": 1, "input_filters": 32,  "output_filters": 16,  "expand_ratio": 1, "se_ratio": 0.0,  "strides": 1, "conv_type": "fused"},
    {"kernel_size": 3, "num_repeat": 2, "input_filters": 16,  "output_filters": 32,  "expand_ratio": 4, "se_ratio": 0.0,  "strides": 2, "conv_type": "fused"},
    {"kernel_size": 3, "num_repeat": 2, "input_filters": 32,  "output_filters": 48,  "expand_ratio": 4, "se_ratio": 0.0,  "strides": 2, "conv_type": "fused"},
    {"kernel_size": 3, "num_repeat": 3, "input_filters": 48,  "output_filters": 96,  "expand_ratio": 4, "se_ratio": 0.25, "strides": 2, "conv_type": "mbconv"},
    {"kernel_size": 3, "num_repeat": 5, "input_filters": 96,  "output_filters": 112, "expand_ratio": 6, "se_ratio": 0.25, "strides": 1, "conv_type": "mbconv"},
    {"kernel_size": 3, "num_repeat": 8, "input_filters": 112, "output_filters": 192, "expand_ratio": 6, "se_ratio": 0.25, "strides": 2, "conv_type": "mbconv"},
]

# ---- Expected values used by the checks -----------------------------------------
EXPECTED_PARAMS_224 = 5_919_312    # backbone without head, BN moving mean/var included
EXPECTED_NUM_BLOCKS = 21           # 1 + 2 + 2 + 3 + 5 + 8
EXPECTED_NUM_FUSED = 5             # 1 + 2 + 2
EXPECTED_NUM_MBCONV = 16           # 3 + 5 + 8
EXPECTED_STAGE_SIZES_512 = (256, 256, 128, 64, 32, 32, 16)  # stem, stage1..stage6 at 512 px
