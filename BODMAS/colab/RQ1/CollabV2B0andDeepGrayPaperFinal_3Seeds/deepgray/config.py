# -*- coding: utf-8 -*-
"""Stage 1 configuration (binary file -> 512x512 grayscale image -> train/val/test), constants of the paper, run context.

Every parameter is declared ONCE in the `_PARAMETERS` table (group, key, default value, description). From this table
`DEFAULT_CONFIG` and the annotated parameter table written to Result_CollabV2B0andDeepGrayPaper/stage1 are derived (see `parameter_table`).
Labels used in the descriptions: [Paper] = stated directly by the paper; [Proposed] = not stated by the paper, a reasonable
choice made by the specification; [New] = exists only in this project and differs from the paper.
"""
import copy
import os
from dataclasses import dataclass
from pathlib import Path

from .utils import DGError

# ═══ Constants of the paper ═══
PAPER_CLASSES = ("trojan", "worm", "backdoor", "dropper", "ransomware", "downloader", "virus", "benign")
PAPER_PRE_COUNTS = {"trojan": 15674, "worm": 5137, "backdoor": 2275, "dropper": 367,
                    "ransomware": 421, "benign": 1083, "downloader": 529, "virus": 192}   # before balancing
PAPER_TARGET_COUNTS = {"trojan": 3020, "worm": 3010, "benign": 2805, "downloader": 2305,
                       "backdoor": 2275, "dropper": 2259, "ransomware": 2236, "virus": 1262}   # after balancing
PAPER_SPLIT_TOTALS = {"train": 11501, "val": 3835, "test": 3836}
PAPER_TOTAL = 19172
BODMAS_EXCLUDED = ("informationstealer", "rootkit", "cryptominer", "pua", "exploit", "p2p-worm", "trojan-gamethief")
SPLIT_NAMES = ("train", "val", "test")
EVAL_SPLITS = ("val", "test")   # the two "blind" subsets when EVAL_LAYOUT = "flat"

# ═══ Parameter table: (group, key, default value, description) ═══
_G_GENERAL, _G_INPUT, _G_STEP2, _G_STEP4, _G_PLAN, _G_STEP67, _G_EXPORT = (
    "General", "Data input", "Step 2: 2D matrix (Organize to a 2D vector)", "Step 4: PCA compression and resize",
    "Class plan (Data Selection)", "Steps 6-7: Data Augmentation and data split", "Data export")
_PARAMETERS = [
    (_G_GENERAL, "SEED", 42,
     "A single random seed for every stochastic step: sampling under the class cap (Data Selection), Data Augmentation and the "
     "train/validation/test split."),
    (_G_GENERAL, "WORKERS", max(1, min(8, os.cpu_count() or 1)),
     "Number of parallel processes for Steps 1-4 (binary -> image) and for generating augmented images. Results do not depend "
     "on it. 1 = no parallelism."),
    (_G_GENERAL, "MAX_INPUT_MIB", 64,
     "[Proposed] Files larger than this (MiB) are dropped at scanning time, before class capping, so every class keeps enough "
     "original samples. The paper states no size limit."),
    (_G_GENERAL, "FORCE_RECOMPUTE", False,
     "True: ignore the caches of converted and augmented images and recompute everything."),
    (_G_GENERAL, "ROUNDTRIP_CHECK", True,
     "True: Step 3 (Visualize as a grayscale image) runs a round-trip check (encode to PNG, decode, compare every pixel) proving "
     "that no byte was altered. False is faster."),
    (_G_INPUT, "SOURCES", [],
     "List of data sources. Each source is {'zip': path} or {'root': folder} with 'rule': 'directory' (the first sub-folder name "
     "is the class label) or 'fixed' (plus 'fixed_label': one label for all files). Filled in by the notebook."),
    (_G_INPUT, "CLASSES", PAPER_CLASSES,
     "[Paper] The 8 classes of Data Selection (BODMAS malware + DikeDataset benign). Files of any other class are dropped at "
     "Step 5 and the reason is recorded."),
    (_G_STEP2, "WIDTH_POLICY", "nataraj_table",
     "[Proposed] How the width W of the 2D matrix is chosen: 'nataraj_table' (by file size), 'fixed', 'sqrt_n' or 'custom'."),
    (_G_STEP2, "FIXED_WIDTH", 256, "Width W used when WIDTH_POLICY = 'fixed'."),
    (_G_STEP2, "CUSTOM_WIDTH", 256, "Width W used when WIDTH_POLICY = 'custom'."),
    (_G_STEP4, "PCA_MODE", "A",
     "[Proposed] 'A' = keep enough components for the variance threshold, then reconstruct the H x W image (compression of the "
     "information, size unchanged); 'B' = a single principal component (H x 1 image)."),
    (_G_STEP4, "PCA_VARIANCE_THRESHOLD", 0.95,
     "[Paper] Cumulative explained-variance threshold of the PCA compression, in the open interval (0, 1) (95 %)."),
    (_G_STEP4, "TARGET_SIZE", 512, "[Paper] Side length in pixels of the square image after resizing (512 x 512)."),
    (_G_STEP4, "RESIZE_MODE", "app",
     "[Proposed] 'app' = bilinear stretch to 512 x 512 | 'paper_assumed' = zero-pad to a square then bicubic (for experiments "
     "only, NOT from the paper)."),
    (_G_PLAN, "PLAN_PRESET", "paper",
     "[Paper] 'paper': per-class target = number of images after balancing in the paper (19,172 in total), cap = min(samples "
     "before balancing, target); benign = exactly 1,083 samples. 'custom': no default cap/target, set them with PLAN_OVERRIDES."),
    (_G_PLAN, "PLAN_OVERRIDES", {},
     "Per-class override, e.g. {'trojan': {'cap': 500, 'target': 800}}. cap=None: use every file; target=None: no augmentation."),
    (_G_PLAN, "PLAN_RATIO_WARN", 3.0,
     "Warn when a class is augmented by more than this factor (risk of overfitting)."),
    (_G_STEP67, "SPLIT_BEFORE_AUGMENT", False,
     "[Paper] False = mode C: Data Augmentation first, then the 60/20/20 split (paper order, leakage PRESENT and reported). "
     "True = split the original samples first (modes A/B: no leakage but DIFFERENT from the paper)."),
    (_G_STEP67, "AUGMENT_VAL_TEST", False,
     "Only when SPLIT_BEFORE_AUGMENT = True: False = mode A (augment the training set only; validation/test keep original "
     "images) | True = mode B (all 3 subsets)."),
    (_G_STEP67, "GROUP_SPLIT_PAPER_ORDER", False,
     "[New] Only when SPLIT_BEFORE_AUGMENT = False: True = split by source-file group (no leakage, but subset sizes deviate from "
     "the paper)."),
    (_G_STEP67, "TRAIN_RATIO", 0.6, "[Paper] Training ratio (training + validation + test must sum to 1)."),
    (_G_STEP67, "VAL_RATIO", 0.2, "[Paper] Validation ratio."),
    (_G_STEP67, "TEST_RATIO", 0.2, "[Paper] Test ratio."),
    (_G_STEP67, "AUGMENT_PROFILE", "app",
     "'app' = rotation / shift / shear / zoom / horizontal flip in the style of Keras ImageDataGenerator [Paper: transformation "
     "types] | 'safe' = integer pixel shift + brightness/contrast + noise, no flip/rotation/shear/zoom [New, DIFFERENT from the "
     "paper]."),
    (_G_STEP67, "AUGMENT_SOURCE", "random",
     "'random' = every augmented copy comes from an original sample drawn at random WITH replacement | 'balanced' = copies are "
     "spread evenly over all original samples [New]."),
    (_G_STEP67, "AUGMENT_APP",
     {"rotation": True, "width_shift": True, "height_shift": True, "shear": True, "zoom": True, "horizontal_flip": True,
      "rotation_range": 10.0, "width_shift_range": 0.1, "height_shift_range": 0.1, "shear_range": 0.1,
      "zoom_range": 0.1, "fill_mode": "nearest"},
     "Profile 'app' (transformation types: [Paper]; magnitudes: [Proposed]). rotation_range in DEGREES; shifts < 1 are fractions "
     "of the image size; shear_range in DEGREES (not a fraction)."),
    (_G_STEP67, "AUGMENT_SAFE",
     {"max_shift_px": 8, "contrast": 0.10, "brightness": 8.0, "noise_sigma": 3.0},
     "Profile 'safe': shift up to max_shift_px whole pixels, contrast +-contrast, brightness +-brightness, Gaussian noise with "
     "sigma noise_sigma."),
    (_G_EXPORT, "PNG_COMPRESS_LEVEL", 1, "PNG compression level 0-9. PNG is always lossless; level 1 = fast."),
    (_G_EXPORT, "EVAL_LAYOUT", "flat",
     "[New] 'flat' = val/ and test/ are flat folders with anonymized file names, labels in val_labels.csv / test_labels.csv "
     "(blind test) | 'by_class' = <subset>/<class>/<hex>.png. File names of train/val/test are all anonymized (no '_augN'); the "
     "real id is in dataset_manifest.csv. Stage 2 reads both."),
]
DEFAULT_CONFIG = {key: value for _g, key, value, _d in _PARAMETERS}
_DESCRIPTIONS = {key: (group, description) for group, key, _v, description in _PARAMETERS}


def validate_config(cfg):
    errs = []
    ratios = (cfg["TRAIN_RATIO"], cfg["VAL_RATIO"], cfg["TEST_RATIO"])
    if abs(sum(ratios) - 1.0) > 1e-6 or any(r < 0 for r in ratios) or ratios[0] <= 0:
        errs.append(f"The split ratios must sum to 1 and train must be > 0 (currently {ratios}).")
    if not cfg["SOURCES"]:
        errs.append("SOURCES is empty: at least one source {'zip': ...} or {'root': ...} is required.")
    for i, s in enumerate(cfg["SOURCES"]):
        if ("zip" in s) == ("root" in s):
            errs.append(f"SOURCES[{i}] must contain exactly one of 'zip' or 'root'.")
        if s.get("rule", "directory") not in ("directory", "fixed"):
            errs.append(f"SOURCES[{i}]: rule must be 'directory' or 'fixed'.")
        if s.get("rule") == "fixed" and not str(s.get("fixed_label", "")).strip():
            errs.append(f"SOURCES[{i}]: rule 'fixed' requires fixed_label (there is no default, to avoid a benign-only dataset).")
    if not (0.0 < cfg["PCA_VARIANCE_THRESHOLD"] < 1.0):
        errs.append("PCA_VARIANCE_THRESHOLD must lie in the open interval (0, 1).")
    if cfg["TARGET_SIZE"] <= 0:
        errs.append("TARGET_SIZE must be > 0.")
    for key, allowed in (("WIDTH_POLICY", ("nataraj_table", "fixed", "sqrt_n", "custom")), ("PCA_MODE", ("A", "B")),
                         ("RESIZE_MODE", ("app", "paper_assumed")), ("AUGMENT_PROFILE", ("app", "safe")),
                         ("AUGMENT_SOURCE", ("random", "balanced")), ("PLAN_PRESET", ("paper", "custom")),
                         ("EVAL_LAYOUT", ("flat", "by_class"))):
        if cfg[key] not in allowed:
            errs.append(f"{key} must be one of {allowed}, got {cfg[key]!r}.")
    if cfg["AUGMENT_APP"]["fill_mode"] not in ("constant", "nearest", "reflect", "wrap"):
        errs.append("AUGMENT_APP['fill_mode'] must be constant/nearest/reflect/wrap.")
    if len(set(cfg["CLASSES"])) != len(cfg["CLASSES"]) or not cfg["CLASSES"]:
        errs.append("CLASSES is empty or contains duplicate names.")
    if errs:
        raise DGError("DG-PL-005", "Invalid configuration:\n   - " + "\n   - ".join(errs))


def make_config(overrides=None):
    """Full configuration = defaults + `overrides` (only the keys to change). A mistyped key is an error, never silently ignored."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["CLASSES"] = tuple(cfg["CLASSES"])
    for key, v in (overrides or {}).items():
        if key not in cfg:
            raise DGError("DG-PL-005", f"Unknown parameter: {key!r}.", f"Valid keys: {sorted(cfg)}")
        if key in ("AUGMENT_APP", "AUGMENT_SAFE") and isinstance(v, dict):
            cfg[key].update(v)
        else:
            cfg[key] = tuple(v) if key == "CLASSES" else v
    validate_config(cfg)
    return cfg


def parameter_table(cfg):
    """List of (group, key, value in use, description), to be written by utils.write_parameters."""
    return [(_DESCRIPTIONS[k][0], k, cfg[k], _DESCRIPTIONS[k][1]) for k in DEFAULT_CONFIG]


@dataclass
class Ctx:
    """Run context of Stage 1.

    cfg:     configuration (make_config).
    work:    working directory on the local disk of Colab (fast): images/, images_aug/, tmp_in/, intermediate tables.
    out:     output_stage1 on the local disk: train/, val/, test/, *_labels.csv, dataset_manifest.csv, class_index.json.
    results: statistics tables, charts and report of Stage 1. On Colab this is a LOCAL folder (fast writes, immune to Drive
             errors); the notebook syncs it to Result_CollabV2B0andDeepGrayPaper/stage1 on Drive (cells 1.4 and 1.5), together
             with output_stage1.
    """
    cfg: dict
    work: Path
    out: Path
    results: Path

    def __post_init__(self):
        self.work, self.out, self.results = Path(self.work), Path(self.out), Path(self.results)
        for name in ("images", "images_aug", "tmp_in"):
            (self.work / name).mkdir(parents=True, exist_ok=True)

    @property
    def seed(self):
        return self.cfg["SEED"]

    @property
    def classes(self):
        return tuple(self.cfg["CLASSES"])

    @property
    def ratios(self):
        return (self.cfg["TRAIN_RATIO"], self.cfg["VAL_RATIO"], self.cfg["TEST_RATIO"])

    def abs_path(self, p):
        """Paths stored in the tables are relative to `work` (or absolute)."""
        p = Path(p)
        return p if p.is_absolute() else self.work / p

    def rel_to_work(self, p):
        try:
            return Path(p).resolve().relative_to(self.work.resolve()).as_posix()
        except ValueError:
            return str(p)


# ═══ Subset sizes when splitting by ratio (used by the class plan and the split) ═══
def val_fraction_of_rest(ratios):
    """Validation fraction of the remainder after taking the test set (0.2 / 0.8 = 0.25 with 60/20/20)."""
    tr, va, _ = ratios
    return va / (tr + va) if va > 0 else 0.0


def per_class_split_sizes(n, ratios):
    """(train, val, test) produced by the split step for a class of n samples. This split gives exactly the 11,501 / 3,835 / 3,836
    of the paper: test = ceil(te*n) first, then val = ceil((va/(tr+va)) * remainder)."""
    import math
    tr, va, te = ratios
    n_test = math.ceil(te * n) if te > 0 else 0
    rest = n - n_test
    n_val = math.ceil(val_fraction_of_rest(ratios) * rest) if va > 0 else 0
    return rest - n_val, n_val, n_test


def required_min_samples(ratios):
    """Smallest class size for which every subset with a ratio > 0 gets at least 1 sample (= 3 with 60/20/20)."""
    need = [r > 0 for r in ratios]
    for n in range(max(1, sum(need)), 100_000):
        if all(s >= 1 for s, k in zip(per_class_split_sizes(n, ratios), need) if k):
            return n
    raise DGError("DG-PL-003", f"No valid class size exists for the ratios {ratios}.")
