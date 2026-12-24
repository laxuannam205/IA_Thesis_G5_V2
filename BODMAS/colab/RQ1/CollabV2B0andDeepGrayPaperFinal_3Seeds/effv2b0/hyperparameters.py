# -*- coding: utf-8 -*-
"""Stage 2 parameter table with descriptions (written to Result_CollabV2B0andDeepGrayPaper/stage2/<run>/stage2_hyperparameters.md and .csv).

Every field of `TrainingConfig` has a description line in `DESCRIPTIONS` (group, description). If a new field is added to the
dataclass and forgotten here, `parameter_table` raises an error immediately, so that the annotated table is never incomplete.
"""
from dataclasses import asdict

from deepgray.utils import write_parameters

from . import config as c

_D, _C, _M, _L, _S1, _S2 = ("Data", "General", "Model", "Loss function", "Phase 1: head training (frozen backbone)",
                            "Phase 2: fine-tuning")
DESCRIPTIONS = {
    "data_dir": (_D, "Root folder holding train/validation/test (output_stage1 produced by Stage 1)."),
    "results_dir": (_D, "Parent folder of the runs. The notebook writes to the Colab local disk, then syncs to "
                        "Result_CollabV2B0andDeepGrayPaper/stage2 on Drive."),
    "run_name": (_D, "Folder name of this run. Nothing is overwritten if the folder already has content."),
    "run_dir": (_D, "Overrides the run folder entirely (used internally for multi-seed runs)."),
    "max_images_per_class": (_D, "Use only the first N images of each class. ONLY for a quick test run; None = use everything (real results)."),
    "show_sample_images": (_D, "True: display the grid of sample (grayscale) images in the notebook. False: do not display it; the file sample_images_train.png is saved either way."),
    "seed": (_C, "Fixed seed for Python, NumPy, TensorFlow and data shuffling. Change it to measure the variation of the results."),
    "image_size": (_C, "Input image size (height, width). Stage 1 already produces 512 x 512 images; images of a different size raise an error (no silent resize)."),
    "batch_size": (_C, "Number of images per update step. Lower it (16 -> 8) when the GPU runs out of memory."),
    "mixed_precision": (_C, "True: compute in float16 on the GPU (faster, less memory). The final softmax layer is always float32. Set False if the loss becomes NaN."),
    "weights": (_M, "Initial backbone weights: 'imagenet' (EfficientNetV2B0 pre-trained on ImageNet, transfer learning, recommended) or 'none' (train from scratch)."),
    "dropout": (_M, "Dropout rate of the classification head (against overfitting). 0.3 = 30 % of the units are dropped at random during training."),
    "head_bn": (_M, "True: add BatchNormalization to the head. Default False."),
    "label_smoothing": (_L, "Softens the one-hot labels (0.1: the true class gets 0.9, the rest is shared evenly) so the model is less over-confident."),
    "class_weight": (_L, "Handles class imbalance: 'balanced' (w = N / (K x n_class), small classes get larger weights, applied as sample weights) or 'none' (all classes equal)."),
    "phase1_epochs": (_S1, "Maximum number of epochs. The backbone is frozen, only the head learns."),
    "phase1_learning_rate": (_S1, "Learning rate of Adam. 1e-3 is safe because only the head (few parameters) is updated."),
    "phase1_patience": (_S1, "Early stopping: stop when the validation macro-F1 has not improved for this many consecutive epochs."),
    "unfreeze_from": (_S2, "Unfreeze the backbone from this block onwards: 'block6a' (light), 'block5a' (more layers) or a layer name. Every BatchNormalization stays frozen."),
    "phase2_epochs": (_S2, "Maximum number of epochs. 0 (default) = no second stage: a single stage with a frozen backbone, as in the paper."),
    "phase2_learning_rate": (_S2, "Initial learning rate of AdamW. MUST be small (1e-4): a rate of 1e-3 was measured to collapse the features when the backbone is unfrozen."),
    "weight_decay": (_S2, "Weight-decay coefficient of AdamW (regularization)."),
    "final_lr_ratio": (_S2, "Cosine decay lowers the learning rate to lr x this ratio at the end of Phase 2."),
    "phase2_patience": (_S2, "Early stopping: stop when the validation macro-F1 has not improved for this many consecutive epochs."),
}

# Fields of the optional second stage; they are left out of the written tables and reports while phase2_epochs = 0
PHASE2_FIELDS = tuple(k for k, (group, _d) in DESCRIPTIONS.items() if group == _S2)
_S1_SINGLE = "Training (frozen backbone, only the head is trained)"   # name of the phase 1 group when there is no second stage

# Values fixed in the code (not configuration fields), written out so that the results explain themselves
FIXED_SETTINGS = [
    ("Fixed in code", "backbone", "EfficientNetV2B0 built from scratch (21 blocks: 5 Fused-MBConv + 16 MBConv)",
     "Built from basic Keras layers; the ImageNet weights are copied by layer name from keras.applications."),
    ("Fixed in code", "input", "grayscale image replicated to 3 channels, scale [0, 1]; ImageNet normalization lives inside the model",
     "The pipeline only divides by 255 (Normalize step); there is no online augmentation because Stage 1 already applied offline Data Augmentation."),
    ("Fixed in code", "head", "GlobalAveragePooling -> (BatchNorm) -> Dropout -> Dense softmax float32", "8-class classifier."),
    ("Fixed in code", "backbone call", "training=False", "BatchNorm runs in inference mode and stochastic depth is off, preserving the ImageNet statistics."),
    ("Fixed in code", "drop_connect_rate", c.DEFAULT_DROP_CONNECT_RATE, "Maximum stochastic-depth rate of the backbone (only effective when training with training=True)."),
    ("Fixed in code", "BN momentum / epsilon", f"{c.BN_MOMENTUM} / {c.BN_EPSILON}", "As in the official Keras model so that the ImageNet weights can be loaded."),
    ("Fixed in code", "activation", c.ACTIVATION, "Swish activation."),
    ("Fixed in code", "loss", "CategoricalCrossentropy (label smoothing, one-hot labels)", "No focal loss."),
    ("Fixed in code", "model selection", "highest validation macro-F1 (checked after every epoch)",
     "The weights of the best epoch are restored. The test set is used only ONCE at the end and plays no part in model selection."),
]


def parameter_table(cfg):
    """List of (group, name, value, description) for every field of TrainingConfig, then the values fixed in the code."""
    values = asdict(cfg)
    missing = sorted(set(values) - set(DESCRIPTIONS))
    if missing:
        raise KeyError(f"Missing description for the parameters {missing} in effv2b0/hyperparameters.py (DESCRIPTIONS).")
    two_phase = cfg.phase2_epochs > 0
    rows = [(DESCRIPTIONS[k][0], k, v, DESCRIPTIONS[k][1]) for k, v in values.items() if two_phase or k not in PHASE2_FIELDS]
    order = list(dict.fromkeys(d[0] for d in DESCRIPTIONS.values()))
    rows.sort(key=lambda r: order.index(r[0]))
    if not two_phase:
        rows = [(_S1_SINGLE if g == _S1 else g, k, v, d) for g, k, v, d in rows]
    return rows + FIXED_SETTINGS


def write_stage2_parameters(folder, cfg):
    """Write stage2_hyperparameters.md and stage2_hyperparameters.csv into `folder`."""
    return write_parameters(parameter_table(cfg), folder, "stage2_hyperparameters",
                            "Stage 2 hyperparameters (EfficientNetV2B0 training)")
