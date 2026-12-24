#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py v3.21 — two-stage EfficientNetV2 training for experiments A and B (same model, same recipe).

v3.21 turns early stopping off by default (everything else is the same as with v3.19 / v3.20):
  - --patience-1 / --patience-2 default 0 = no early stopping: stage 1 always runs --epochs-1 (10) epochs and stage 2
    --epochs-2 (30), so the cosine decay of stage 2 always reaches its end. The weights kept are still those with the
    highest val macro-F1 of the two stages. A value N > 0 stops a stage after N epochs in a row without a better val score.
  Runs made with v3.19 or earlier used 3 / 7; v3.20 (5 / 15) made no run (config.json keeps the values of every run).

v3.20 changed the early-stopping defaults only (everything else is the same as with v3.19):
  - --patience-1 3 -> 5: stage 1 stops after 5 epochs in a row without a better val macro-F1 (at most 10 epochs).
  - --patience-2 7 -> 15: stage 2 stops after 15 epochs in a row without a better val macro-F1 (at most 30 epochs).
  Runs made with v3.19 or earlier used 3 / 7 (config.json keeps "patience_1" / "patience_2" of every run).

v3.19 records where and when a run was trained (training itself is the same as with v3.18):
  - GPU name and memory (nvidia-smi; TensorFlow's device details when nvidia-smi is missing) in config.json
    ("gpu_devices") and metrics.json ("gpu"); [] = no GPU.
  - start and end time in UTC: config.json "started_utc", metrics.json "started_utc" / "finished_utc" (with "runtime_min").
  - one line "GPU ... | started ... UTC | finished ... UTC | N min" as line 2 of report.txt, and "GPU: ... | started ..."
    at the top of the output (train_log.txt). Only GPUs TensorFlow sees are named: a CPU run records [] / "none (CPU)".

v3.18 changes --native only (a run without --native is the same as with v3.16 and v3.17):
  - XLA off (model.compile jit_compile=False). Keras turns XLA on by default when a GPU is present; XLA compiles the model
    again for every new image size (3,373 sizes in the BODMAS grayscale set), which costs time and host memory, and the
    memory of the notebook Bodmas_8_Gray_Native_Memory was measured without XLA.
  - every 200 training steps and at the end of every epoch, a line "  [mem] ..." with the host memory (process RSS,
    available) and the GPU memory (current, peak) is written to the output (train_log.txt).

v3.17 adds two options; both are off by default, so a run without them is the same as with v3.16:
  --native        the images are given to the model at their STORED size, without any resize (e.g. the grayscale images of
                  Nataraj et al., 2011: fixed width from the file size, variable height). The model input is H x W x channels with
                  H and W free; a 1-channel image is repeated on 3 channels inside the model (layer gray_to_3), so the input
                  pipeline holds 1 channel only. One image per step (--batch-size 1, the default with --native), mixed precision
                  on (needed for the largest images on a 15 GB GPU, measured with the notebook Bodmas_8_Gray_Native_Memory).
                  Needs --aug 1 and --aug-balance 0 (the 8 p4m symmetries need a square image), no --robust-eval.
  --grad-accum N  the optimizer applies the mean gradient of N steps (Keras optimizer gradient_accumulation_steps): with
                  --native --grad-accum 16 every update uses 16 images, the batch of the other runs. 1 = off (default).
                  The learning-rate schedule still counts steps (images), as without the option.

Data (master_dataset_manifest.csv):
  --protocol fixed : experiment A, uses the `split` column (train / val / test).
  --protocol kfold : experiment B, one run (--repeat r, --fold k) of repeated k-fold.
                     Fold column = fold_id (r = 0) or fold_id_r<r>. Test = fold k; train = the remaining folds,
                     of which --inner-val (15%) is split off, stratified by class, as validation (seeded by r, k).
                     The `split` column is not used (it may be absent).
  Without a manifest, or with one that lacks the needed column, the script prepares the data itself (v3.8) with
  --data-seed (default 42; independent of --seed, so runs with several training seeds share one split):
    no --manifest    the table is the image folder itself: <data-root>/<folder>/<class_label>/<sample_id>.png
    no `split`       fixed: random split inside every class with --split-ratio (default 0.6 0.2 0.2). Classes in
                     name order, rows in sample_id order, one generator; n_val = round(n·r_val), n_test = round(n·r_test),
                     the rest is train (the rule of step ⑤ of the notebook Bodmas_8_Random_V2: same seed, same split).
    no fold column   kfold: --folds (default 5) stratified folds, seeded by --data-seed + r.
  Every image given to the model is listed in image_list.csv (sample_id, class_label, split, transform).
  v3.9: no lock-box handling any more: a manifest must hold only the rows to use.
  v3.10: the script stops with a message when a `split` column holds a value other than train / val / test,
         when train, val or test has no row, and when --folds is below 2.
Model     : keras.applications.EfficientNetV2<variant> by default (or any ImageNet CNN via --arch,
            e.g. ResNet50, DenseNet121, MobileNetV3Large, ConvNeXtTiny, VGG16, Xception...).
            Uses include_preprocessing=True when the network supports it, otherwise the matching preprocess_input.
            Head: GAP -> Dropout (--dropout, default 0.2 since v3.11; 0.3 before) -> Dense(softmax). BatchNorm always frozen.
              --label-smoothing 0.0      default since v3.12 (the default of keras.losses.CategoricalCrossentropy; 0.1 before)
              --stochastic-depth off     default (v3.15, as up to v3.11): the stochastic-depth Dropout layers that
                                         keras.applications builds into the backbone get rate 0, so the only dropout of every
                                         architecture is the head Dropout. This keeps architectures comparable: EfficientNetV2
                                         has such layers (drop_connect_rate 0.2), ResNet50 has none.
              --stochastic-depth library keeps the rates of the library (the default of v3.12 – v3.14); they act in training
                                         only, in BOTH stages, also in frozen blocks.
            The recipe of the notebook Bodmas_8_Random_V2: --dropout 0.3 --label-smoothing 0.1
Stage 1   : backbone frozen, head only (Adam).
Stage 2   : unfreeze from --unfreeze-from (default: last block chosen per architecture, e.g. block6a / conv5_block1),
            AdamW + cosine decay; kept only if better than stage 1.
Epoch selection: highest val macro-F1 (ties -> lower val loss). Validation runs exactly once per epoch.

Image types (--image), path = <data-root>/<folder>/<class_label>/<sample_id>.png, same split for all:
  gray     dataset8_grayscale_512   1 channel, 512, 8-bit     rgb     dataset8_rgb_512   3 channels, 512, 8-bit
  gray256  dataset8_gray_256        1 channel, 256, 8-bit     rgb256  dataset8_rgb_256   3 channels, 256, 8-bit
  gem      dataset8_gem             3 channels, 256, 16-bit (Conti et al., 2022)
  gray256full dataset8_gray_256_full 1 channel, 256, 8-bit, NOT deduplicated (uses its own manifest)
  (--image-dir overrides the folder name; IMCFN 256 images use --image rgb256 --image-dir <IMCFN folder>).
  --src-size N (v3.16): the images of the folder are stored at N x N, not at the size of the image type (0 = the size of
                the image type). The model input follows it unless --img-size is given, e.g.
                --image gray256 --image-dir bodmas_gray_224 --src-size 224 reads 1-channel 8-bit images of 224 x 224.
                The script stops with a message when an image of the run is not stored at that size (read from the PNG headers).

Class imbalance (v3.4):
  --loss focal [--focal-gamma 2]   focal loss (Lin et al., 2017) instead of cross-entropy
  --sampler balanced               every batch samples classes equally (oversampling); disables class weights
  Always also reports "test_logit_adjusted": logits adjusted by training-set class frequencies
  (Menon et al., 2021), with tau chosen on VAL and then applied to test. --img-size 0 = native size of the image type.

Leakage-free data augmentation (v3.5; the transforms are written as the p4m formula since v3.7):
  --aug <code>    applied to the TRAINING SET only, inside the input pipeline: for every image and every epoch one
                  of the 8 rotation–flip symmetries of the square is drawn at random with the configuration's
                  probabilities. Val/test are never transformed.
                  Default "1" = no augmentation: runs IDENTICALLY to v3.4 (no extra random operations).
                  The 8 symmetries are the p4m group of Cohen & Welling (ICML 2016, Group Equivariant Convolutional
                  Networks, section 4.3, Eq. 4) with zero translation (u, v) = (0, 0):
                      g(m, r, u, v) = [ (-1)^m cos(rπ/2)   -(-1)^m sin(rπ/2)   u ]
                                      [        sin(rπ/2)           cos(rπ/2)   v ]    m ∈ {0, 1} mirror,
                                      [               0                   0    1 ]    0 ≤ r < 4 quarter turns
                      [L_g f](x) = f(g⁻¹ x)    the pixel landing at x is the one that came from g⁻¹ x
                  with x = [x y 1]ᵀ, x = column − (W − 1)/2, y = row − (H − 1)/2 (origin at the image centre, y down).
                  Every g(m, r) permutes the pixels of a square image: no interpolation, no padding.
                  Codes (the same images as v3.5 / v3.6 and the notebook DeepGray_TangCuong_HuanLuyen.ipynb):
                    1   100% g(0, 0) original
                    2a  100% g(1, 0) horizontal flip        2b  100% g(1, 2) vertical flip
                    2c  100% g(0, 2) rotate 180°            2d  100% g(0, 1) rotate 90° (clockwise)
                    2e  100% g(0, 3) rotate 270°            2f  100% g(1, 1) main-diagonal flip (transpose)
                    2g  100% g(1, 3) anti-diagonal flip (anti-transpose)
                    2h  100% transformed, 1/7 each of the 7 non-identity g(m, r)
                    3   50% original + 50% split equally over the 7 non-identity g(m, r)
                  Reproducible since v3.8: for every stage and epoch the order of the images and the transform of each
                  image are drawn with numpy generators seeded by (--seed, stage, epoch), so the same seed gives the
                  same draws. (v3.5 – v3.7 drew inside the parallel tf.data map, which did not repeat between runs.)
  --robust-eval   additionally evaluates on the test set transformed by each of the 8 g(m, r) (inference only),
                  writing robust_eval.csv and metrics["robust_eval"]. Transform "I" equals the normal test.

Class balancing by augmentation (v3.8; step ⑥ of the notebook Bodmas_8_Random_V2, done inside the input pipeline):
  --aug-balance N classes with FEWER than N files (all parts together) get every TRAIN image accompanied by its 7
                  non-identity g(m, r): 8 versions per original, nothing is written to disk. 0 = off.
  --aug-balance mean  (v3.13; THE DEFAULT since v3.14, it was 0 = off before) the classes are chosen on the TRAIN part alone: a class is augmented when it has fewer
                  train images than the arithmetic mean over the classes (train images / number of classes).
                  With --aug-cap largest the rule has no free number: at most 7 transforms per image, and no class
                  above the largest class.
                  A transformed image identical to an image already in the set is dropped.
  --aug-cap       "largest" (default): after augmentation no class may have more train images than the largest class
                  has train originals; a class that would exceed it gets fewer transforms per original (every original
                  the same number ± 1; which originals and which transforms are drawn with --data-seed).
                  An integer = that limit; "none" = no limit.
                  Class weights and the logit-adjustment prior use the train counts AFTER augmentation. Val/test are
                  never transformed. Needs --aug 1 (no other --aug code); not combined with --sampler balanced.

Outputs (--out-dir): config.json, image_list.csv, architecture.txt, history.csv, best.keras, metrics.json, report.txt,
                     predictions_{val,test}.csv, robust_eval.csv (with --robust-eval),
                     curves.png, confusion_matrix_{val,test}.png, per_class_f1.png (figures; --no-plots skips them)

  python train.py --protocol fixed --manifest data/master_dataset_manifest.csv --data-root data \\
      --image gray --out-dir runs/A_gray
  python train.py --protocol kfold --repeat 0 --fold 3 --manifest ... --data-root data \\
      --image gray --out-dir runs/B_gray/r0_f3
  python train.py --protocol fixed ... --image gray256 --aug 3 --robust-eval --seed 2 --out-dir runs/aug3_s2
  python train.py --protocol fixed --data-root data --image gem --aug-balance mean --out-dir runs/gem_balanced
"""
import argparse
import collections
import functools
import hashlib
import inspect
import json
import math
import platform
import re
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score, confusion_matrix, f1_score,
                             log_loss, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
                             top_k_accuracy_score)

keras = tf.keras
VERSION = "train.py v3.21"
# name -> (default folder, channels, native size, bits per channel)
IMAGES = {"gray": ("dataset8_grayscale_512", 1, 512, 8),
          "rgb": ("dataset8_rgb_512", 3, 512, 8),
          "gray256": ("dataset8_gray_256", 1, 256, 8),
          "rgb256": ("dataset8_rgb_256", 3, 256, 8),
          "gem": ("dataset8_gem", 3, 256, 16),
          "gray256full": ("dataset8_gray_256_full", 1, 256, 8)}  # not deduplicated (own manifest)
_ALT_DIRS = {"gem": ("bodmas_gem",)}                            # other folder names of the same image type (the top folder of bodmas_gem.zip)

# ----------------------------------------------------------------------------- augmentation (v3.5; p4m formula v3.7)
# The 8 rotation–flip symmetries of the square = the p4m group with zero translation (Cohen & Welling, ICML 2016, Eq. 4):
# name -> (m, r) of g(m, r). Same order, names and resulting images as v3.5 / v3.6.
P4M = {"I": (0, 0),                                             # original
       "H": (1, 0),                                             # horizontal flip (mirror left <-> right)
       "V": (1, 2),                                             # vertical flip (mirror top <-> bottom)
       "R180": (0, 2),                                          # rotate 180°
       "R90": (0, 1),                                           # rotate 90° clockwise on screen (y points down)
       "R270": (0, 3),                                          # rotate 270°
       "T": (1, 1),                                             # main-diagonal flip (transpose)
       "Tp": (1, 3)}                                            # anti-diagonal flip (anti-transpose)
TRANSFORMS = list(P4M)
_NON_ID = TRANSFORMS[1:]
_COS, _SIN = (1, 0, -1, 0), (0, 1, 0, -1)                       # cos(rπ/2), sin(rπ/2) for r = 0..3, exact


def _p(**kw):
    p = np.zeros(len(TRANSFORMS))
    for k, v in kw.items():
        p[TRANSFORMS.index(k)] = v
    assert abs(p.sum() - 1) < 1e-9, kw
    return p


AUG_CONFIGS = {
    "1": ("100% g(0, 0) original", _p(I=1)),
    "2a": ("100% g(1, 0) horizontal flip", _p(H=1)),
    "2b": ("100% g(1, 2) vertical flip", _p(V=1)),
    "2c": ("100% g(0, 2) rotate 180°", _p(R180=1)),
    "2d": ("100% g(0, 1) rotate 90° (clockwise)", _p(R90=1)),
    "2e": ("100% g(0, 3) rotate 270°", _p(R270=1)),
    "2f": ("100% g(1, 1) main-diagonal flip", _p(T=1)),
    "2g": ("100% g(1, 3) anti-diagonal flip", _p(Tp=1)),
    "2h": ("100% transformed, 1/7 per non-identity g(m, r)", _p(**{t: 1 / 7 for t in _NON_ID})),
    "3": ("50% original + 50% split over the 7 non-identity g(m, r)", _p(I=0.5, **{t: 0.5 / 7 for t in _NON_ID})),
}


def g_p4m(m, r, u=0, v=0):
    """g(m, r, u, v) of p4m (Cohen & Welling, 2016, Eq. 4): a 3 x 3 integer matrix acting on column vectors [x y 1]ᵀ."""
    if m not in (0, 1) or not 0 <= r < 4:
        raise ValueError(f"p4m needs m in {{0, 1}} and 0 <= r < 4, got m = {m}, r = {r}")
    s = (-1) ** m
    return np.array([[s * _COS[r], -s * _SIN[r], u], [_SIN[r], _COS[r], v], [0, 0, 1]], dtype=int)


@functools.lru_cache(maxsize=None)
def p4m_source_index(size):
    """[L_g f](x) = f(g⁻¹ x) as a lookup table for a size x size image: row t (order of TRANSFORMS) holds, for every pixel
    x of the new image in row-major order, the flat index of its source pixel g⁻¹ x. Pixel coordinates: x = column − (size − 1)/2,
    y = row − (size − 1)/2 (origin at the image centre, y down). With (u, v) = (0, 0) every row is a permutation of the pixels."""
    rows, cols = np.divmod(np.arange(size * size), size)
    c = (size - 1) / 2
    X = np.stack([cols - c, rows - c, np.ones(size * size)])   # 3 x n, columns [x y 1]ᵀ
    table = []
    for m, r in P4M.values():
        src = np.linalg.inv(g_p4m(m, r)) @ X                    # g⁻¹ x
        src_col, src_row = np.rint(src[0] + c).astype(np.int64), np.rint(src[1] + c).astype(np.int64)
        flat = src_row * size + src_col
        assert np.array_equal(np.sort(flat), np.arange(size * size)), (m, r)   # a permutation: no pixel lost, none added
        table.append(flat)
    return np.stack(table).astype(np.int32)


def apply_transform(img, idx):
    """[L_g f](x) = f(g⁻¹ x) for g = g(m, r) of TRANSFORMS[idx]. img: tensor H x W x C with H = W (static shape);
    idx: index 0..7 into TRANSFORMS. A pixel moves with all its channels."""
    size, ch = img.shape[0], img.shape[-1]
    if size is None or ch is None or size != img.shape[1]:
        raise ValueError(f"p4m needs a square image with a static shape, got {img.shape}")
    src = tf.gather(tf.constant(p4m_source_index(size)), tf.cast(idx, tf.int32))
    return tf.reshape(tf.gather(tf.reshape(img, [size * size, ch]), src), [size, size, ch])


def epoch_plan(y, a, k, epochs, stage):
    """v3.8 · The random part of training with --aug, drawn BEFORE training with numpy only: for every epoch of one stage,
    the rows to visit (in order) and the transform of each. Returns two int32 arrays of shape (epochs, m).
    The generator of an epoch is seeded by (--seed, stage, epoch) alone, so the same seed gives the same plan.
    --sampler none: m = number of train rows, a permutation of the rows. --sampler balanced: m = steps × batch, every
    position draws a class uniformly, then the next image of a shuffled pass over that class (oversampling)."""
    n, probs = len(y), AUG_CONFIGS[a.aug][1]
    rows, transforms = [], []
    for e in range(epochs):
        rng = np.random.default_rng([a.seed, stage, e])
        if a.sampler == "balanced":
            m = math.ceil(n / a.batch_size) * a.batch_size
            members = [np.flatnonzero(y == c) for c in range(k) if np.any(y == c)]
            cls = rng.integers(0, len(members), m)
            order = np.empty(m, np.int64)
            for j, sel in enumerate(members):
                need = int(np.sum(cls == j))
                if need:
                    passes = [rng.permutation(sel) for _ in range(math.ceil(need / len(sel)))]
                    order[cls == j] = np.concatenate(passes)[:need]
        else:
            order = rng.permutation(n)
        rows.append(order)
        transforms.append(rng.choice(len(TRANSFORMS), size=len(order), p=probs))
    return np.stack(rows).astype(np.int32), np.stack(transforms).astype(np.int32)


# ----------------------------------------------------------------------------- data preparation in the script (v3.8)
_ORDER = ["class_label", "sample_id"]                           # the row order every seeded draw below works in


def scan_images(folder):
    """The table of an image folder <folder>/<class_label>/<sample_id>.png (used when no --manifest is given)."""
    rows = [(p.stem, d.name) for d in sorted(folder.iterdir()) if d.is_dir() for p in sorted(d.glob("*.png"))] \
        if folder.is_dir() else []
    if not rows:
        raise SystemExit(f"[x] No image <class_label>/<sample_id>.png found in {folder}. Check --data-root / --image-dir.")
    return pd.DataFrame(rows, columns=["sample_id", "class_label"])


def random_split(df, ratio, seed):
    """train / val / test inside every class (step ⑤ of the notebook Bodmas_8_Random_V2, random method): classes in name
    order, rows in sample_id order, ONE generator seeded by `seed` shuffles class after class; n_val = round(n·ratio[1]),
    n_test = round(n·ratio[2]), the rest is train. Returns a Series aligned with df."""
    rng = np.random.default_rng(seed)
    part = pd.Series("", index=df.index, dtype=object)
    for _, group in df.sort_values(_ORDER, kind="stable").groupby("class_label"):
        n = len(group)
        n_val, n_test = round(n * ratio[1]), round(n * ratio[2])
        n_train = n - n_val - n_test
        idx = rng.permutation(group.index.to_numpy())
        part.loc[idx[:n_train]] = "train"
        part.loc[idx[n_train:n_train + n_val]] = "val"
        part.loc[idx[n_train + n_val:]] = "test"
    return part


def stratified_folds(df, n_folds, seed):
    """Fold number 0 .. n_folds − 1 of every row: stratified by class, shuffled with `seed` (rows in class, sample_id order)."""
    from sklearn.model_selection import StratifiedKFold
    d = df.sort_values(_ORDER, kind="stable")
    fold = pd.Series(-1, index=df.index)
    for f, (_, test) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(d, d["class_label"])):
        fold.loc[d.index[test]] = f
    return fold


# the 7 non-identity g(m, r) in the order of step ⑥ of the notebook: (0,1) (0,2) (0,3) (1,0) (1,1) (1,2) (1,3)
_BALANCE_CASES = [TRANSFORMS.index(t) for t in sorted(_NON_ID, key=P4M.get)]


def balance_by_augmentation(train, files_per_class, a):
    """v3.8 · Step ⑥ of the notebook Bodmas_8_Random_V2 (deepgray/balance.py + augment.augment_train with the p4m cases),
    without writing images: the train rows of the classes with fewer than a.aug_balance files are repeated with a
    column `t` = index into TRANSFORMS of the g(m, r) the input pipeline applies (original rows: t = 0).
    Limit a.aug_cap ("largest" = train originals of the largest class, an int, or "none"): a class that would exceed it
    gets limit − n new images instead of 7n; every original gets the same number of transforms (± 1; which originals get
    one more is drawn with a.data_seed) taken in a seeded random order. A transformed image whose pixels equal an image
    already in the set (SHA-256) is dropped and the next transform taken. Rows are handled in class, sample_id order.
    Returns (train table with the column t, report dict)."""
    tr = train.sort_values(_ORDER, kind="stable").reset_index(drop=True).assign(t=0)
    if a.aug_balance == "mean":                                 # v3.13: chosen on the train part alone
        counts = tr["class_label"].value_counts()
        mean = float(counts.mean())
        flagged = sorted(c for c, n in counts.items() if n < mean)
        rule = f"classes with fewer train images than the mean of the classes ({mean:.1f})"
    else:
        flagged = sorted(c for c, n in files_per_class.items() if n < a.aug_balance)
        rule = f"classes with fewer than {a.aug_balance} files"
    sub = tr[tr["class_label"].isin(flagged)]
    limit = (None if a.aug_cap == "none" else int(tr["class_label"].value_counts().max()) if a.aug_cap == "largest"
             else int(a.aug_cap))
    sel_rng = np.random.default_rng([a.data_seed, 6])           # drawn only for a class the limit cuts
    n_cases, plan, per_class = len(_BALANCE_CASES), {}, {}
    for label, group in sub.groupby("class_label"):
        idx = group.index.to_numpy()
        full = len(idx) * n_cases
        allowed = full if limit is None else max(0, min(full, limit - len(idx)))
        per_class[label] = {"originals": len(idx), "new_without_cap": full, "new_allowed": allowed, "cut": allowed < full}
        if allowed < full:
            base, extra = divmod(allowed, len(idx))
            plus = set(sel_rng.choice(idx, extra, replace=False).tolist()) if extra else set()
            for i in idx:
                plan[i] = (base + (1 if i in plus else 0), sel_rng.permutation(n_cases).tolist())

    def pixels(i):                                              # the stored values of one image as (pixels, channels)
        raw = tf.io.decode_png(tf.io.read_file(str(a.data_root / tr.at[i, "img_path"])), channels=a.channels,
                               dtype=tf.uint16 if a.bits == 16 else tf.uint8).numpy()
        if raw.shape[:2] != (a.src_size, a.src_size):
            raise SystemExit(f"[x] {tr.at[i, 'img_path']}: image is {raw.shape[:2]}, expected {a.src_size} x {a.src_size}.")
        return raw.reshape(-1, raw.shape[-1])

    digest = lambda px: hashlib.sha256(np.ascontiguousarray(px).tobytes()).hexdigest()
    existing = {digest(pixels(i)) for i in sub.index}
    table, new, skipped = p4m_source_index(a.src_size), [], 0
    for i in sub.index:
        px = pixels(i)
        target, order = plan.get(i, (None, range(n_cases)))
        made = 0
        for c in order:
            if target is not None and made >= target:
                break
            h = digest(px[table[_BALANCE_CASES[c]]])
            if h in existing:                                   # no new distinct image: drop this transform
                skipped += 1
                continue
            existing.add(h)
            new.append((i, _BALANCE_CASES[c]))
            made += 1
    if new:
        src, t = zip(*new)
        tr = pd.concat([tr, tr.loc[list(src)].assign(t=list(t))], ignore_index=True)
    after = tr["class_label"].value_counts()
    for label, d in per_class.items():
        d["train_after"] = int(after[label])
        d["new_made"] = d["train_after"] - d["originals"]
    return tr, {"threshold": a.aug_balance, "rule": rule, "classes": flagged, "cap": a.aug_cap, "limit": limit, "data_seed": a.data_seed,
                "transforms": [TRANSFORMS[c] for c in _BALANCE_CASES], "skipped_identical": skipped, "per_class": per_class}


# ----------------------------------------------------------------------------- utilities
def png_size(path):
    """(width, height) of a PNG file, read from its header (v3.16)."""
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24]) if len(head) == 24 and head[12:16] == b"IHDR" else (0, 0)


def image_paths(df, a):
    """Relative path of the a.image image for every manifest row."""
    return a.image_dir + "/" + df["class_label"] + "/" + df["sample_id"] + ".png"


def _auc(fn, y_bin, score):
    return float(fn(y_bin, score)) if 0 < y_bin.sum() < len(y_bin) else None


def summarize(y, prob, classes):
    """Common classification metrics from true labels y and probabilities prob (n, k)."""
    k, p, L = len(classes), prob.argmax(1), list(range(len(classes)))
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, p)),
           "balanced_accuracy": float(balanced_accuracy_score(y, p))}
    for avg in ("macro", "weighted"):
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=L, average=avg, zero_division=0)
        out |= {f"{avg}_precision": float(pr), f"{avg}_recall": float(rc), f"{avg}_f1": float(f1)}
    out |= {"mcc": float(matthews_corrcoef(y, p)), "cohen_kappa": float(cohen_kappa_score(y, p, labels=L)),
            "top2_accuracy": float(top_k_accuracy_score(y, prob, k=2, labels=L)),
            "log_loss": float(log_loss(y, np.clip(prob, 1e-7, 1), labels=L))}
    aucs = [_auc(roc_auc_score, y == c, prob[:, c]) for c in L]
    aps = [_auc(average_precision_score, y == c, prob[:, c]) for c in L]
    out["roc_auc_macro_ovr"] = float(np.mean([v for v in aucs if v is not None])) if any(aucs) else None
    out["pr_auc_macro"] = float(np.mean([v for v in aps if v is not None])) if any(aps) else None
    if "benign" in classes:                                   # detection: malware (positive) vs benign (negative)
        b = classes.index("benign")
        t, q = y != b, p != b
        tp, fn, fp, tn = int(np.sum(t & q)), int(np.sum(t & ~q)), int(np.sum(~t & q)), int(np.sum(~t & ~q))
        out["benign_vs_malware"] = {
            "detection_rate": tp / max(tp + fn, 1), "false_positive_rate": fp / max(fp + tn, 1),
            "false_negative_rate": fn / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "accuracy": (tp + tn) / max(len(y), 1),
            "roc_auc": _auc(roc_auc_score, t, 1 - prob[:, b]), "tp": tp, "fn": fn, "fp": fp, "tn": tn}
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    out["per_class"] = {c: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                            "support": int(sup[i]), "roc_auc": aucs[i]} for i, c in enumerate(classes)}
    return out


# ----------------------------------------------------------------------------- data & model
# Architecture family -> (submodule holding preprocess_input, default layer/block unfrozen in stage 2)
_ARCH_FAMILIES = (
    ("efficientnetv2", "efficientnet_v2", "block6a"),
    ("efficientnet", "efficientnet", "block6a"),
    ("convnext", "convnext", "stage_3"),
    ("resnet101v2", "resnet_v2", "conv5_block1"),
    ("resnet152v2", "resnet_v2", "conv5_block1"),
    ("resnet50v2", "resnet_v2", "conv5_block1"),
    ("resnetv2", "resnet_v2", "conv5_block1"),
    ("resnet", "resnet", "conv5_block1"),
    ("densenet", "densenet", "conv5_block1"),
    ("mobilenetv3large", "mobilenet_v3", "expanded_conv_12"),
    ("mobilenetv3small", "mobilenet_v3", "expanded_conv_8"),
    ("mobilenetv3", "mobilenet_v3", "expanded_conv_8"),
    ("mobilenetv2", "mobilenet_v2", "block_13_"),
    ("mobilenet", "mobilenet", "conv_dw_11"),
    ("vgg16", "vgg16", "block5_"),
    ("vgg19", "vgg19", "block5_"),
    ("xception", "xception", "block13_"),
    ("inceptionresnetv2", "inception_resnet_v2", "block8_1"),
    ("inceptionv3", "inception_v3", "mixed8"),
    ("nasnet", "nasnet", "auto"),
)


def resolve_arch(arch_name):
    """Returns (canonical_name, model_cls, has_builtin_prep, preprocess_fn, default_unfreeze)."""
    cmap = {n.lower(): n for n in dir(keras.applications)
            if not n.startswith("_") and callable(getattr(keras.applications, n))}
    canon = cmap.get(arch_name.lower())
    if canon is None:
        raise SystemExit(f"[x] Architecture '{arch_name}' not found in keras.applications.")
    model_cls = getattr(keras.applications, canon)
    has_builtin = "include_preprocessing" in inspect.signature(model_cls).parameters
    low = canon.lower()
    submod, default_unfreeze = next(
        ((m, u) for pfx, m, u in _ARCH_FAMILIES if low.startswith(pfx)), (None, "auto"))
    prep_fn = None
    if not has_builtin:
        if submod and hasattr(keras.applications, submod):
            prep_fn = getattr(getattr(keras.applications, submod), "preprocess_input", None)
        if prep_fn is None:
            prep_fn = getattr(sys.modules.get(model_cls.__module__), "preprocess_input", None)
    return canon, model_cls, has_builtin, prep_fn, default_unfreeze


def make_ds(part, a, k, train=False, weights=None, fixed_t=None, plan=None):
    """Input pipeline of one part. A transform g(m, r) is applied to an image in exactly one of three cases:
    part["t"] (v3.8, --aug-balance): the fixed transform index of that row (0 = original);
    plan      (v3.8, random --aug, training only): (rows, transforms) of epoch_plan(), one row of each array per epoch;
              the dataset then holds every epoch of the stage one after the other, each batched on its own;
    fixed_t   (v3.5, robust eval): one transform index applied to every image.
    Otherwise the image is given as stored."""
    ch, src, bits = a.channels, a.src_size, a.bits
    native = getattr(a, "native", False)                      # v3.17: images at their stored size
    par = 2 if native else tf.data.AUTOTUNE                   # v3.17: a native image can hold 90 M pixels: few images in memory at once
    paths = [str(a.data_root / p) for p in part["img_path"]]
    w = part["y"].map(dict(enumerate(weights))).to_numpy(np.float32) if weights is not None else None
    row_t = part["t"].to_numpy(np.int32) if "t" in part.columns else None
    _, _, _, prep_fn, _ = resolve_arch(a.arch)

    def image(path, t=None):
        raw = tf.io.decode_png(tf.io.read_file(path), channels=ch, dtype=tf.uint16 if bits == 16 else tf.uint8)
        x = tf.ensure_shape(tf.cast(raw, tf.float32), [None, None, ch] if native else [src, src, ch])
        if bits == 16:
            x = x / 257.0                                     # 0..65535 -> 0..255 (the model's preprocessing scale)
        if t is not None:                                     # training set only: --aug-balance row or random --aug draw
            x = apply_transform(x, t)
        elif fixed_t is not None:                             # v3.5: robust eval
            x = apply_transform(x, fixed_t)
        if native and in_model_gray(a):                       # v3.17: no resize; the model repeats the channel (layer gray_to_3)
            return x
        if ch == 1:
            x = tf.repeat(x, 3, axis=-1)
        if not native and a.img_size != src:
            x = tf.image.resize(x, [a.img_size] * 2, method="area")
        if prep_fn is not None:                              # separate normalization for CNNs without built-in preprocessing
            x = prep_fn(x)
        return x

    if plan is not None:                                      # v3.8: every random choice was made in epoch_plan()
        t_paths, t_y = tf.constant(paths), tf.constant(part["y"].to_numpy(np.int32))
        t_w = tf.constant(w) if w is not None else None

        def by_row(i, t):
            out = (image(tf.gather(t_paths, i), t), tf.one_hot(tf.gather(t_y, i), k))
            return out + ((tf.gather(t_w, i),) if t_w is not None else ())

        def one_epoch(rows, transforms):
            return (tf.data.Dataset.from_tensor_slices((rows, transforms))
                    .map(by_row, num_parallel_calls=tf.data.AUTOTUNE).batch(a.batch_size))

        return tf.data.Dataset.from_tensor_slices(plan).flat_map(one_epoch).prefetch(tf.data.AUTOTUNE)

    if row_t is not None:                                     # v3.8: --aug-balance, the transform is a column of the row
        def load(path, y, t, *sw):
            return (image(path, t), tf.one_hot(y, k), *sw)
    else:
        def load(path, y, *sw):
            return (image(path), tf.one_hot(y, k), *sw)

    cols = ((paths, part["y"].to_numpy(np.int32)) + ((row_t,) if row_t is not None else ())
            + ((w,) if w is not None else ()))
    if train and a.sampler == "balanced":                     # one infinite stream per class, mixed equally -> balanced batches
        y_all = part["y"].to_numpy(np.int32)
        streams = []
        for c in range(k):
            sel = np.flatnonzero(y_all == c)
            if len(sel):
                sub = tuple(np.asarray(col)[sel] for col in cols)
                streams.append(tf.data.Dataset.from_tensor_slices(sub)
                               .shuffle(len(sel), seed=a.seed + c, reshuffle_each_iteration=True).repeat())
        ds = tf.data.Dataset.sample_from_datasets(streams, weights=[1 / len(streams)] * len(streams), seed=a.seed)
        return ds.map(load, num_parallel_calls=par).batch(a.batch_size).prefetch(par)
    ds = tf.data.Dataset.from_tensor_slices(cols)
    if train:
        ds = ds.shuffle(len(paths), seed=a.seed, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=par).batch(a.batch_size).prefetch(par)


def in_model_gray(a):
    """v3.17 · --native with a 1-channel image and a CNN with built-in preprocessing: the model takes H x W x 1 and repeats the
    channel itself (layer gray_to_3), so the input pipeline holds one channel per image instead of three."""
    return getattr(a, "native", False) and a.channels == 1 and resolve_arch(a.arch)[2]


def build(a, k):
    _, model_cls, has_builtin, _, _ = resolve_arch(a.arch)
    native = getattr(a, "native", False)                      # v3.17: input H x W free
    kw = {"include_top": False, "weights": None if a.weights == "none" else "imagenet",
          "input_shape": (None, None, 3) if native else (a.img_size, a.img_size, 3)}
    if has_builtin:
        kw["include_preprocessing"] = True
    if in_model_gray(a):                                      # v3.17: 1 channel in, repeated on 3 before the backbone
        gray = keras.Input((None, None, 1), name="image")
        kw["input_tensor"] = keras.layers.Concatenate(axis=-1, name="gray_to_3")([gray, gray, gray])
    base = model_cls(**kw)
    if a.stochastic_depth == "off":                           # the default (v3.15); "library" keeps the rates
        for layer in base.layers:
            if isinstance(layer, keras.layers.Dropout):
                layer.rate = 0.0
    x = keras.layers.GlobalAveragePooling2D(name="avg_pool")(base.output)
    x = keras.layers.Dropout(a.dropout, name="head_dropout")(x)
    out = keras.layers.Dense(k, activation="softmax", dtype="float32", name="pred")(x)
    return keras.Model(base.input, out), base


def set_trainable(base, start=None):
    """start=None: freeze all; 'all': unfreeze all; 'auto': unfreeze the last 30% of layers; otherwise unfreeze from the layer matching `start`. BN always frozen."""
    names = [l.name for l in base.layers]
    if start is None:
        idx = len(names)
    elif start == "all":
        idx = 0
    elif start == "auto":
        idx = int(len(names) * 0.7)
    else:
        idx = next((i for i, n in enumerate(names)
                    if n.startswith(start) or f"_{start}_" in n), None)
    if idx is None:
        raise SystemExit(f"[x] No layer matches '{start}' in backbone {base.name}.")
    base.trainable = start is not None
    for i, l in enumerate(base.layers):
        l.trainable = i >= idx and not isinstance(l, keras.layers.BatchNormalization)


class ValMonitor(keras.callbacks.Callback):
    """Validation once per epoch: macro-F1 (ties -> val loss), keeps the best weights, early stopping if patience > 0, restores at stage end."""

    def __init__(self, ds, y, k, patience, ls, stage, best=None):
        super().__init__()
        self.ds, self.y, self.k, self.patience, self.ls, self.stage = ds, y, k, patience, ls, stage
        self.best = best or {"f1": -1.0, "loss": math.inf, "w": None, "stage": None, "epoch": 0}
        self.wait, self.rows = 0, []

    def on_epoch_end(self, epoch, logs=None):
        prob = self.model.predict(self.ds, verbose=0)
        p = prob.argmax(1)
        t = np.eye(self.k)[self.y] * (1 - self.ls) + self.ls / self.k
        loss = float(-np.mean(np.sum(t * np.log(np.clip(prob, 1e-7, 1)), axis=1)))
        f1 = float(f1_score(self.y, p, average="macro", labels=range(self.k), zero_division=0))
        better = f1 > self.best["f1"] + 1e-4 or (abs(f1 - self.best["f1"]) <= 1e-4 and loss < self.best["loss"])
        if better:
            self.best = {"f1": f1, "loss": loss, "w": self.model.get_weights(), "stage": self.stage, "epoch": epoch + 1}
            self.wait = 0
        else:
            self.wait += 1
        self.rows.append({"stage": self.stage, "epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()},
                          "val_loss": loss, "val_accuracy": float(np.mean(p == self.y)), "val_macro_f1": f1})
        print(f"  [val] stage {self.stage} epoch {epoch + 1}: macro-F1 {f1:.4f} | loss {loss:.4f}"
              + ("  <- best" if better else ""))
        if self.patience > 0 and self.wait >= self.patience:                    # v3.21: patience 0 = no early stopping
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best["w"] is not None:
            self.model.set_weights(self.best["w"])


def gpu_devices():
    """v3.19: name and memory (MiB) of the GPUs TensorFlow trains on: nvidia-smi, or TensorFlow's device details when
    nvidia-smi is missing. [] when TensorFlow sees no GPU (a CPU run), even if nvidia-smi lists a card."""
    tf_gpus = tf.config.list_physical_devices("GPU")
    if not tf_gpus:
        return []
    found = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        for line in out.strip().splitlines():
            name, mem = (x.strip() for x in line.rsplit(",", 1))
            found.append({"name": name, "memory_mib": int(float(mem))})
    except (OSError, subprocess.SubprocessError, ValueError):
        found = []
    if len(found) != len(tf_gpus):                                              # e.g. CUDA_VISIBLE_DEVICES hides some cards
        found = []
        for d in tf_gpus:
            try:
                name = tf.config.experimental.get_device_details(d).get("device_name")
            except Exception:                                                   # details are not available on every build
                name = None
            found.append({"name": name or d.name, "memory_mib": None})
    return found


def gpu_text(gpus):
    """'Tesla T4, 15360 MiB' (several GPUs joined with ' + '); 'none (CPU)' without a GPU."""
    return " + ".join(g["name"] + (f", {g['memory_mib']} MiB" if g["memory_mib"] else "") for g in gpus) or "none (CPU)"


class MemoryLog(keras.callbacks.Callback):
    """v3.18 · --native: host and GPU memory every `every` training steps and at the end of every epoch (after validation)."""

    def __init__(self, stage, every=200):
        super().__init__()
        self.stage, self.every = stage, every
        self.gpu = bool(tf.config.list_physical_devices("GPU"))

    def line(self, where):
        parts = []
        try:
            import psutil
            vm = psutil.virtual_memory()
            parts.append(f"host RSS {psutil.Process().memory_info().rss / 2**30:.2f} GB, available {vm.available / 2**30:.2f}"
                         f" of {vm.total / 2**30:.2f} GB")
        except ImportError:
            try:
                rss = next(l for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS"))
                parts.append(f"host RSS {int(rss.split()[1]) / 2**20:.2f} GB")
            except (OSError, StopIteration):
                pass
        if self.gpu:
            m = tf.config.experimental.get_memory_info("GPU:0")
            parts.append(f"GPU current {m['current'] / 2**30:.2f} GB, peak {m['peak'] / 2**30:.2f} GB")
        print(f"  [mem] stage {self.stage} {where}: " + " · ".join(parts), flush=True)

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch + 1

    def on_train_batch_end(self, batch, logs=None):
        if batch == 0 or (batch + 1) % self.every == 0:
            self.line(f"epoch {self.epoch} step {batch + 1}")

    def on_epoch_end(self, epoch, logs=None):
        self.line(f"epoch {epoch + 1} end")


def run_stage(model, ds, epochs, opt, mon, ls, a, steps=None):
    if a.loss == "focal":
        loss = keras.losses.CategoricalFocalCrossentropy(alpha=1.0, gamma=a.focal_gamma, label_smoothing=ls)
    else:
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=ls)
    native = getattr(a, "native", False)
    xla = {"jit_compile": False} if native else {}            # v3.18: --native, no XLA (one compilation per image size otherwise)
    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"], **xla)
    callbacks = [mon] + ([MemoryLog(mon.stage)] if native else [])   # v3.18: memory in train_log.txt
    model.fit(ds, epochs=epochs, steps_per_epoch=steps, callbacks=callbacks, verbose=2)
    return mon


def logit_adjust(prob, prior, tau):
    """p_j ∝ p_j / prior_j^tau (Menon et al., 2021); tau = 0 means no adjustment."""
    q = np.log(np.clip(prob, 1e-12, 1)) - tau * np.log(prior)
    q = np.exp(q - q.max(axis=1, keepdims=True))
    return q / q.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------- description of the run (v3.8)
def architecture_text(model, base, a, k):
    """The structure of the network this run trains, block by block, read from the built model (the backbone itself is
    defined in the Keras library, not in this file). Call it while the backbone is in its stage-2 trainable state."""
    blocks = {}
    for layer in base.layers:
        m = re.match(r"^(.*?block\d+[a-z]?)(?:_|$)", layer.name)
        g = blocks.setdefault(m.group(1) if m else layer.name.split("_")[0],
                              {"layers": 0, "types": collections.Counter(), "params": 0, "trainable": 0, "shape": "?"})
        g["layers"] += 1
        g["types"][type(layer).__name__] += 1
        g["params"] += layer.count_params()
        g["trainable"] += int(sum(np.prod(w.shape) for w in layer.trainable_weights))
        try:
            g["shape"] = "x".join(str(d) for d in layer.output.shape[1:])
        except (AttributeError, ValueError):
            pass
    in_base = set(base.layers)
    head = [l for l in model.layers if l not in in_base]
    rates = [float(l.rate) for l in base.layers if isinstance(l, keras.layers.Dropout)]
    n_drop = len(rates)
    shape = ((f"H x W x 1 at the stored size of every image (no resize), repeated on 3 channels by the layer gray_to_3"
              if in_model_gray(a) else "H x W x 3 at the stored size of every image (no resize)")
             if getattr(a, "native", False) else f"{a.img_size} x {a.img_size} x 3")
    lines = [f"{VERSION} | {a.arch} = keras.applications.{a.arch} (Keras {keras.__version__}), include_top=False, weights "
             f"{a.weights} | input {shape} | {k} classes",
             "The backbone is built by the Keras library; the table below is read from the built model.",
             "",
             f"{'block':<16}{'layers':>7}{'output (HxWxC)':>17}{'parameters':>13}{'trained in stage 2':>20}  layer types"]
    for name, g in blocks.items():
        types = ", ".join(f"{n} {t}" for t, n in g["types"].most_common())
        lines.append(f"{name:<16}{g['layers']:>7}{g['shape']:>17}{g['params']:>13,}{g['trainable']:>20,}  {types}")
    lines += ["", "head: " + " -> ".join(f"{type(l).__name__} ({l.name})" for l in head) + f", {sum(l.count_params() for l in head):,} parameters",
              f"total parameters {model.count_params():,} | stage 1 trains the head only | stage 2 also trains the backbone from "
              f"'{a.unfreeze_from}' on ({sum(g['trainable'] for g in blocks.values()):,} backbone parameters); BatchNormalization "
              "layers stay frozen"
              + ("" if not n_drop else f"; the {n_drop} stochastic-depth Dropout layers of the backbone are set to rate 0 "
                 "(--stochastic-depth off)" if a.stochastic_depth == "off" else
                 f"; the {n_drop} stochastic-depth Dropout layers of the backbone keep the rates of the library "
                 f"({min(rates):.4f} – {max(rates):.4f}) and act during training in both stages")]
    return "\n".join(lines) + "\n"


def save_plots(out_dir, history, best, classes, parts):
    """Figures of the run: curves.png (loss and validation scores per epoch), confusion_matrix_<part>.png and per_class_f1.png.
    parts: {"val": (y, predicted), "test": (y, predicted)}. Skipped with a note when matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print("[i] matplotlib is not installed: no figures written.")
        return
    surface, ink, ink2, muted, grid, axis = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    blue, orange = "#2a78d6", "#eb6834"
    ramp = LinearSegmentedColormap.from_list("blue", [surface, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

    def style(ax, title, pad=6):
        ax.set_facecolor(surface)
        ax.set_title(title, loc="left", color=ink, fontsize=11, fontweight="bold", pad=pad)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.tick_params(colors=muted, labelsize=9, length=0)

    h = pd.DataFrame(history)
    x = np.arange(1, len(h) + 1)
    n1 = int((h["stage"] == 1).sum())
    kept = f"large marker = the epoch kept: stage {best['stage']} epoch {best['epoch']}, macro-F1 {best['f1']:.4f}"
    xlabel = (f"epoch (stage 1: 1 – {n1}, stage 2: {n1 + 1} – {len(h)}, line = start of stage 2)" if 0 < n1 < len(h)
              else "epoch")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=surface)
    for ax, title, series in ((axes[0], "Loss per epoch", (("loss", "train", blue), ("val_loss", "validation", orange))),
                              (axes[1], "Validation scores per epoch",
                               (("val_macro_f1", "macro-F1", blue), ("val_accuracy", "accuracy", orange)))):
        style(ax, title, pad=20)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for col, label, color in series:
            ax.plot(x, h[col], color=color, linewidth=2, label=label, marker="o", markersize=4)
        if 0 < n1 < len(h):                                   # where stage 2 starts
            ax.axvline(n1 + 0.5, color=axis, linewidth=1)
        ax.set_xlabel(xlabel, color=ink2, fontsize=9)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(frameon=False, fontsize=9, labelcolor=ink2, loc="best")
    sel = (0 if best["stage"] == 1 else n1) + best["epoch"]
    if 1 <= sel <= len(h):                                    # the epoch whose weights were kept
        axes[1].plot([sel], [best["f1"]], marker="o", markersize=9, color=blue, markeredgecolor=surface, markeredgewidth=2)
        axes[1].text(0, 1.02, kept, transform=axes[1].transAxes, color=ink2, fontsize=9)
    axes[0].text(0, 1.02, "train = the training loss of the run · validation = cross-entropy with the run's label smoothing, unweighted",
                 transform=axes[0].transAxes, color=ink2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=150, facecolor=surface)
    plt.close(fig)

    k = len(classes)
    for name, (y, p) in parts.items():
        cm = confusion_matrix(y, p, labels=range(k))
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(0.8 * k + 2.6, 0.62 * k + 1.9), facecolor=surface)
        style(ax, f"Confusion matrix, {name} (n = {len(y):,}): count, colour = share of the true class")
        mesh = ax.pcolormesh(share, cmap=ramp, vmin=0, vmax=1, edgecolors=surface, linewidth=2)
        for i in range(k):
            for j in range(k):
                ax.text(j + 0.5, i + 0.5, f"{cm[i, j]:,}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if share[i, j] > 0.5 else ink)
        ax.set_xticks(np.arange(k) + 0.5, classes, rotation=45, ha="right")
        ax.set_yticks(np.arange(k) + 0.5, classes)
        ax.invert_yaxis()
        ax.set_xlabel("predicted class", color=ink2, fontsize=9)
        ax.set_ylabel("true class", color=ink2, fontsize=9)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        bar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=muted, labelsize=8, length=0)
        fig.tight_layout()
        fig.savefig(out_dir / f"confusion_matrix_{name}.png", dpi=150, facecolor=surface)
        plt.close(fig)

    if "test" in parts:
        y, p = parts["test"]
        _, _, f1, sup = precision_recall_fscore_support(y, p, labels=range(k), zero_division=0)
        fig, ax = plt.subplots(figsize=(7.5, 0.45 * k + 1.4), facecolor=surface)
        style(ax, f"F1 per class on test (macro-F1 {f1.mean():.4f})")
        ax.barh(np.arange(k), f1, height=0.55, color=blue)
        for i, v in enumerate(f1):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", color=ink, fontsize=9)
        ax.set_yticks(np.arange(k), [f"{c} (n = {int(s):,})" for c, s in zip(classes, sup)])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / "per_class_f1.png", dpi=150, facecolor=surface)
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Two-stage EfficientNetV2 — experiment A (fixed) and B (kfold)")
    ap.add_argument("--protocol", choices=["fixed", "kfold"], required=True)
    ap.add_argument("--repeat", type=int, default=0, help="kfold: repeat r (0 = column fold_id)")
    ap.add_argument("--fold", type=int, default=0, help="kfold: fold k used as test")
    ap.add_argument("--inner-val", type=float, default=0.15, help="kfold: validation fraction split off the training part")
    ap.add_argument("--manifest", default=None, type=Path,
                    help="v3.8: optional; without it the table is the image folder <data-root>/<folder>/<class_label>/<sample_id>.png")
    ap.add_argument("--data-seed", type=int, default=42,
                    help="v3.8: seed of the data preparation done by the script (random split, folds, choices under --aug-cap)")
    ap.add_argument("--split-ratio", type=float, nargs=3, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"),
                    help="v3.8: fixed protocol without a `split` column: random split inside every class")
    ap.add_argument("--folds", type=int, default=5, help="v3.8: kfold protocol without a fold column: number of stratified folds")
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--image", choices=list(IMAGES), required=True)
    ap.add_argument("--image-dir", default=None, help="image folder name inside --data-root (default per --image)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--arch", default=None,
                    help="architecture in keras.applications (e.g. ResNet50, DenseNet121, ConvNeXtTiny...; default per --variant)")
    ap.add_argument("--variant", default="B0", choices=["B0", "B1", "B2", "B3", "S", "M", "L"],
                    help="EfficientNetV2 variant when --arch is not given")
    ap.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--img-size", type=int, default=0, help="0 = native size of the image type")
    ap.add_argument("--src-size", type=int, default=0,
                    help="v3.16: size the images are stored at when it is not the size of the image type (0 = the size of the image type)")
    ap.add_argument("--native", action="store_true",
                    help="v3.17: images at their stored size, no resize (one image per step, mixed precision); needs --aug 1 --aug-balance 0")
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="v3.17: the optimizer applies the mean gradient of N steps (1 = off); --native --grad-accum 16 = 16 images per update")
    ap.add_argument("--batch-size", type=int, default=None, help="default 16; 1 with --native (v3.17)")
    ap.add_argument("--dropout", type=float, default=0.2, help="dropout rate of the head (v3.11: default 0.2; 0.3 up to v3.10)")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="v3.12: default 0.0 (the Keras default); 0.1 up to v3.11")
    ap.add_argument("--stochastic-depth", choices=["library", "off"], default="off",
                    help="off = stochastic-depth rate 0 in the backbone (default; v3.12 – v3.14 had library); "
                         "library = keep the rates of keras.applications")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce", help="ce = cross-entropy; focal = focal loss")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--sampler", choices=["none", "balanced"], default="none",
                    help="balanced = batches sample classes equally (disables class weights)")
    ap.add_argument("--aug", choices=list(AUG_CONFIGS), default="1",
                    help="v3.5: augmentation configuration for the training set (1 = no augmentation)")
    ap.add_argument("--aug-balance", default="mean", metavar="N|mean",
                    help="v3.8: classes with fewer than N files get their train images augmented with the 7 non-identity g(m, r) (0 = off); "
                         "v3.13: mean = classes with fewer train images than the mean of the classes (default since v3.14)")
    ap.add_argument("--aug-cap", default="largest",
                    help="v3.8: limit of train images per augmented class: 'largest' (train originals of the largest class), an integer, or 'none'")
    ap.add_argument("--robust-eval", action="store_true",
                    help="v3.5: also evaluate on the test set transformed by each of the 8 transforms")
    ap.add_argument("--no-plots", action="store_true", help="v3.8: do not write the figures (curves, confusion matrices, F1 per class)")
    ap.add_argument("--epochs-1", type=int, default=10)
    ap.add_argument("--lr-1", type=float, default=1e-3)
    ap.add_argument("--patience-1", type=int, default=0,
                    help="v3.21: stop stage 1 after N epochs in a row without a better val macro-F1; 0 = no early stopping (default)")
    ap.add_argument("--unfreeze-from", default=None,
                    help="layer/block from which stage 2 unfreezes (default chosen per architecture, e.g. block6a / conv5_block1; 'all' = unfreeze all)")
    ap.add_argument("--epochs-2", type=int, default=30, help="0 = skip stage 2")
    ap.add_argument("--lr-2", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--patience-2", type=int, default=0,
                    help="v3.21: stop stage 2 after N epochs in a row without a better val macro-F1; 0 = no early stopping (default)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mixed-precision", action="store_true")
    ap.add_argument("--limit-per-split", type=int, default=0, help="for smoke tests ONLY")
    a = ap.parse_args()
    a.arch, _, has_builtin, _, default_unfreeze = resolve_arch(a.arch or f"EfficientNetV2{a.variant}")
    a.unfreeze_from = a.unfreeze_from or default_unfreeze
    folder, a.channels, native_size, a.bits = IMAGES[a.image]
    if a.src_size < 0:
        raise SystemExit(f"[x] --src-size must be 0 or a positive integer, got {a.src_size}.")
    a.src_size = a.src_size or native_size                                    # v3.16: --src-size
    if not a.image_dir and not (a.data_root / folder).is_dir():              # v3.8: another known name of the same image set
        for alt in _ALT_DIRS.get(a.image, ()):
            if (a.data_root / alt).is_dir():
                print(f"[i] {a.data_root / folder} not found: using the folder {alt}.")
                folder = alt
                break
    a.image_dir = a.image_dir or folder
    a.img_size = a.img_size or a.src_size
    a.batch_size = a.batch_size or (1 if a.native else 16)                   # v3.17
    if a.grad_accum < 1:
        raise SystemExit(f"[x] --grad-accum must be 1 or more, got {a.grad_accum}.")
    if a.native:                                                              # v3.17: images at their stored size
        if a.batch_size != 1:
            raise SystemExit(f"[x] --native gives the images at their own sizes, one per step: --batch-size must be 1, got {a.batch_size} "
                             "(use --grad-accum N for N images per update).")
        if a.aug != "1" or a.aug_balance != "0" or a.robust_eval:
            raise SystemExit("[x] --native needs --aug 1 --aug-balance 0 and no --robust-eval: the p4m symmetries need a square image.")
        a.src_size = a.img_size = None                                        # no fixed size
        if not a.mixed_precision:
            print("[i] --native: mixed precision on (the largest images need it on a 15 GB GPU).")
            a.mixed_precision = True
        print("[i] --native: XLA off (one compilation per image size otherwise); host and GPU memory every 200 steps in train_log.txt.")
    if a.aug_balance != "mean" and not a.aug_balance.isdigit():
        raise SystemExit(f"[x] --aug-balance must be an integer or 'mean', got {a.aug_balance!r}.")
    a.aug_balance = a.aug_balance if a.aug_balance == "mean" else int(a.aug_balance)
    if a.aug_cap not in ("largest", "none") and not a.aug_cap.isdigit():
        raise SystemExit(f"[x] --aug-cap must be 'largest', 'none' or an integer, got {a.aug_cap!r}.")
    if a.aug_balance and (a.aug != "1" or a.sampler == "balanced"):
        raise SystemExit(f"[x] --aug-balance {a.aug_balance} (the default is mean) needs --aug 1 and --sampler none, got --aug {a.aug} "
                         f"--sampler {a.sampler}. Add --aug-balance 0 to run without class balancing by augmentation.")
    if a.protocol == "kfold" and a.folds < 2:
        raise SystemExit(f"[x] --folds must be at least 2, got {a.folds}.")
    if abs(sum(a.split_ratio) - 1) > 1e-9 or min(a.split_ratio) <= 0:
        raise SystemExit(f"[x] --split-ratio must be three positive numbers that add up to 1, got {a.split_ratio}.")

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")       # v3.19: start, end and GPU kept with the results
    gpus = gpu_devices()
    print(f"GPU: {gpu_text(gpus)} | started {started.replace('T', ' ')[:19]} UTC")  # no [i] prefix: train_log.txt only
    a.out_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(a.seed)
    if a.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")

    # --- data ---
    if a.manifest is not None:
        df, source = pd.read_csv(a.manifest, dtype={"sample_id": str}), f"manifest {a.manifest.name}"
    else:                                                                     # v3.8: the image folder is the table
        df, source = scan_images(a.data_root / a.image_dir), f"image folder {a.image_dir} (no manifest)"
    if "split" in df:                                                         # v3.10: only the three parts are known
        odd = ~df["split"].isin(["train", "val", "test"])
        if odd.any():
            raise SystemExit(f"[x] Column split of {source} holds values other than train / val / test: "
                             f"{sorted(df.loc[odd, 'split'].astype(str).unique())} ({int(odd.sum())} rows). "
                             "Remove those rows from the manifest.")
    classes = sorted(df["class_label"].unique())
    k = len(classes)
    df["y"] = df["class_label"].map({c: i for i, c in enumerate(classes)})
    if a.protocol == "kfold":                                                 # -> column `part` = train/val/test
        col = "fold_id" if a.repeat == 0 else f"fold_id_r{a.repeat}"
        if col in df:
            fold, split_source = df[col].astype(int), f"{source}, column {col}"
        else:                                                                 # v3.8: folds made here
            fold = stratified_folds(df, a.folds, a.data_seed + a.repeat)
            split_source = f"{a.folds} stratified folds made by the script (seed {a.data_seed + a.repeat}); {source} has no column {col}"
        if not (fold == a.fold).any():
            raise SystemExit(f"[x] No row in fold {a.fold} (folds present: {sorted(fold.unique().tolist())}).")
        df["part"] = np.where(fold == a.fold, "test", "train")
        rng = np.random.default_rng(10_000 + 100 * a.repeat + a.fold)        # fixed seed per (r, k)
        for _, idx in df[df["part"] == "train"].groupby("class_label").groups.items():
            idx = rng.permutation(np.asarray(idx))
            n_val = int(round(a.inner_val * len(idx))) if len(idx) >= 2 else 0
            df.loc[idx[:max(n_val, 1 if len(idx) >= 2 else 0)], "part"] = "val"
    elif "split" in df:
        df["part"], split_source = df["split"], f"{source}, column split"
    else:                                                                     # v3.8: split made here
        df["part"] = random_split(df, a.split_ratio, a.data_seed)
        split_source = (f"random split made by the script (ratio {' / '.join(f'{r:g}' for r in a.split_ratio)}, "
                        f"seed {a.data_seed}); {source} has no column split")
    if a.limit_per_split:
        df = df.sample(frac=1.0, random_state=a.seed)
        df = df[df.groupby("part").cumcount() < a.limit_per_split]
    df = df.assign(img_path=image_paths(df, a))
    P = {s: df[df["part"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if any(P[s].empty for s in P):                                            # v3.10
        raise SystemExit("[x] Every part needs at least one image, got "
                         + " | ".join(f"{s} {len(P[s])}" for s in P) + f" ({split_source}).")
    miss = [p for p in df["img_path"] if not (a.data_root / p).is_file()]
    if miss:
        raise SystemExit(f"[x] {len(miss)} images missing, e.g. {miss[:3]}. Check --data-root.")
    stored = collections.Counter(png_size(a.data_root / p) for p in df["img_path"])       # v3.16
    odd = {f"{w} x {h}": n for (w, h), n in stored.items() if (w, h) != (a.src_size, a.src_size)}
    if a.native:                                                              # v3.17: every image at its own size
        px = [w * h for (w, h), n in stored.items() for _ in range(n)]
        if min(px) == 0:
            raise SystemExit(f"[x] {sum(n for (w, h), n in stored.items() if w * h == 0)} images in {a.image_dir} have no readable PNG header.")
        print(f"[*] native size: {len(stored)} different sizes · width {min(w for w, _ in stored)} – {max(w for w, _ in stored)} · "
              f"height {min(h for _, h in stored)} – {max(h for _, h in stored)} · pixels median {np.median(px) / 1e6:.2f} M, "
              f"largest {max(px) / 1e6:.2f} M · no resize")
        odd = {}
    if odd:
        raise SystemExit(f"[x] {sum(odd.values())} of {len(df)} images in {a.image_dir} are not stored at {a.src_size} x {a.src_size} "
                         f"(sizes found: {dict(sorted(odd.items(), key=lambda kv: -kv[1])[:5])}). Check --image / --image-dir, or give the stored "
                         "size with --src-size.")
    print(f"[*] data: {split_source}")
    balance_info = None
    if a.aug_balance:                                                         # v3.8: step ⑥, train only
        P["train"], balance_info = balance_by_augmentation(P["train"], df["class_label"].value_counts(), a)
        print(f"[*] class balancing by augmentation (train only): {balance_info['rule']} = "
              + (", ".join(f"{c} {d['originals']} -> {d['train_after']}" + (" (cut by the limit)" if d["cut"] else "")
                           for c, d in balance_info["per_class"].items()) or "none")
              + f" | limit {balance_info['limit']} | identical images dropped {balance_info['skipped_identical']}")
    pd.concat([pd.DataFrame({"sample_id": P[s]["sample_id"], "class_label": P[s]["class_label"], "split": s,
                             "transform": [TRANSFORMS[t] for t in P[s]["t"]] if "t" in P[s] else "I"}) for s in P]
              ).to_csv(a.out_dir / "image_list.csv", index=False)
    cnt = np.bincount(P["train"]["y"], minlength=k)
    if a.sampler == "balanced" and a.class_weight == "balanced":
        print("[i] --sampler balanced: class weights disabled to avoid correcting the imbalance twice.")
        a.class_weight = "none"
    cw = cnt.sum() / (k * np.maximum(cnt, 1)) if a.class_weight == "balanced" else np.ones(k)
    steps_ep = math.ceil(len(P["train"]) / a.batch_size)
    tag = (("fixed (split column)" if "split" in df else "fixed (split made by the script)") if a.protocol == "fixed"
           else f"kfold r{a.repeat} f{a.fold}")
    print(f"[*] {tag}: train {len(P['train'])} | val {len(P['val'])} | test {len(P['test'])}")
    print("[*] class weight: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(classes, cw)))
    print(f"[*] augmentation (train only): {a.aug} = {AUG_CONFIGS[a.aug][0]}"
          + (" | robust eval: yes" if a.robust_eval else ""))

    random_aug = a.aug != "1"
    ds_tr = None if random_aug else make_ds(P["train"], a, k, train=True, weights=cw)
    ds_va, ds_te = make_ds(P["val"], a, k), make_ds(P["test"], a, k)
    y_tr, y_va, y_te = P["train"]["y"].to_numpy(), P["val"]["y"].to_numpy(), P["test"]["y"].to_numpy()

    def train_ds(stage, epochs):
        """(training dataset, steps per epoch) of one stage. With a random --aug code (v3.8) the dataset holds the `epochs`
        epochs of the stage as planned by epoch_plan(), so the number of steps per epoch is given to fit()."""
        if random_aug:
            return make_ds(P["train"], a, k, train=True, weights=cw, plan=epoch_plan(y_tr, a, k, epochs, stage)), steps_ep
        return ds_tr, (steps_ep if a.sampler == "balanced" else None)

    aug_info = {"config": a.aug, "desc": AUG_CONFIGS[a.aug][0],
                "probs": dict(zip(TRANSFORMS, [round(float(v), 6) for v in AUG_CONFIGS[a.aug][1]])),
                "p4m": {t: list(mr) for t, mr in P4M.items()},          # (m, r) of g(m, r) behind every transform name
                "balance": balance_info}                                 # v3.8: --aug-balance (None = off)
    cfg = {"script": VERSION, "created": datetime.now().isoformat(timespec="seconds"),
           "args": {kk: str(v) if isinstance(v, Path) else v for kk, v in vars(a).items()},
           "manifest_sha256": hashlib.sha256(a.manifest.read_bytes()).hexdigest() if a.manifest else None,
           "data": split_source, "classes": classes,
           "protocol": tag, "sizes": {s: len(P[s]) for s in P},
           "train_counts": dict(zip(classes, cnt.tolist())), "class_weight": dict(zip(classes, cw.tolist())),
           "augmentation": aug_info,
           "versions": {"python": platform.python_version(), "tensorflow": tf.__version__},
           "gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
           "gpu_devices": gpus, "started_utc": started}                      # v3.19: GPU name and memory, start time (UTC)
    if a.native:                                                              # v3.17: read as "<image_dir>, native px" by the notebooks
        cfg["args"]["img_size"] = cfg["args"]["src_size"] = "native"
    (a.out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- training ---
    model, base = build(a, k)
    set_trainable(base, a.unfreeze_from)                                      # v3.8: the stage-2 state, only to describe it
    (a.out_dir / "architecture.txt").write_text(architecture_text(model, base, a, k), encoding="utf-8")
    print(f"\n--- Stage 1: head only, Adam lr={a.lr_1:g} ---")
    set_trainable(base, None)
    ds_1, sp = train_ds(1, a.epochs_1)
    accum = {"gradient_accumulation_steps": a.grad_accum} if a.grad_accum > 1 else {}   # v3.17: --grad-accum
    if accum:
        print(f"[*] gradient accumulation: one update per {a.grad_accum} steps = {a.grad_accum * a.batch_size} images per update")
    m1 = run_stage(model, ds_1, a.epochs_1, keras.optimizers.Adam(a.lr_1, **accum),
                   ValMonitor(ds_va, y_va, k, a.patience_1, a.label_smoothing, 1), a.label_smoothing, a, sp)
    rows, best = m1.rows, m1.best
    if a.epochs_2 > 0:
        print(f"\n--- Stage 2: unfreeze from {a.unfreeze_from}, AdamW lr={a.lr_2:g} cosine ---")
        set_trainable(base, a.unfreeze_from)
        steps = steps_ep * a.epochs_2
        opt = keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(a.lr_2, steps, alpha=0.01),
                                     weight_decay=a.weight_decay, **accum)
        ds_2, sp = train_ds(2, a.epochs_2)
        m2 = run_stage(model, ds_2, a.epochs_2, opt,
                       ValMonitor(ds_va, y_va, k, a.patience_2, a.label_smoothing, 2, best=best), a.label_smoothing,
                       a, sp)
        rows, best = rows + m2.rows, m2.best
    pd.DataFrame(rows).to_csv(a.out_dir / "history.csv", index=False)
    model.save(a.out_dir / "best.keras")
    print(f"[*] Selected: stage {best['stage']} epoch {best['epoch']} (val macro-F1 {best['f1']:.4f})")

    # --- evaluation ---
    def predict(ds, part, name):
        prob = model.predict(ds, verbose=0)
        out = pd.DataFrame({"sample_id": part["sample_id"], "true": part["class_label"],
                            "pred": [classes[i] for i in prob.argmax(1)]})
        out[[f"p_{c}" for c in classes]] = prob
        out.to_csv(a.out_dir / f"predictions_{name}.csv", index=False)
        return prob

    q_va, q_te = predict(ds_va, P["val"], "val"), predict(ds_te, P["test"], "test")
    p_te = q_te.argmax(1)
    res = {"protocol": a.protocol, "repeat": a.repeat if a.protocol == "kfold" else None,
           "fold": a.fold if a.protocol == "kfold" else None, "arch": a.arch, "sizes": {s: len(P[s]) for s in P},
           "augmentation": aug_info, "seed": a.seed,
           "selected": {"stage": best["stage"], "epoch": best["epoch"], "val_macro_f1": best["f1"]},
           "val": summarize(y_va, q_va, classes), "test": summarize(y_te, q_te, classes)}
    prior = np.maximum(cnt, 1) / cnt.sum()                                    # class frequencies on TRAIN
    taus = np.round(np.arange(-1.0, 2.01, 0.25), 2)
    f1s = [f1_score(y_va, logit_adjust(q_va, prior, t).argmax(1), average="macro", labels=range(k), zero_division=0)
           for t in taus]
    tau = float(max(zip(f1s, -np.abs(taus), taus))[2])                        # chosen on VAL; ties -> tau closest to 0
    res["logit_adjust"] = {"tau": tau, "val_macro_f1": float(max(f1s)),
                           "grid": {str(t): float(f) for t, f in zip(taus, f1s)}}
    res["test_logit_adjusted"] = summarize(y_te, logit_adjust(q_te, prior, tau), classes)
    print(f"[*] Logit adjustment: tau = {tau} (val macro-F1 {max(f1s):.4f}) -> test macro-F1 "
          f"{res['test_logit_adjusted']['macro_f1']:.4f}")
    if a.robust_eval:                                                         # v3.5
        rob = []
        for i, t in enumerate(TRANSFORMS):
            q = q_te if t == "I" else model.predict(make_ds(P["test"], a, k, fixed_t=i), verbose=0)
            s = summarize(y_te, q, classes)
            rob.append({"test_transform": t, "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                        "balanced_accuracy": s["balanced_accuracy"],
                        **{f"recall_{c}": s["per_class"][c]["recall"] for c in classes}})
        pd.DataFrame(rob).to_csv(a.out_dir / "robust_eval.csv", index=False)
        res["robust_eval"] = rob
        print("[*] Robust eval (macro-F1 on transformed test): "
              + ", ".join(f"{r['test_transform']}={r['macro_f1']:.4f}" for r in rob))
    if not a.no_plots:                                                        # v3.8
        save_plots(a.out_dir, rows, best, classes, {"val": (y_va, q_va.argmax(1)), "test": (y_te, p_te)})
    res["runtime_min"] = round((time.time() - t0) / 60, 1)
    res["started_utc"], res["finished_utc"] = started, datetime.now(timezone.utc).isoformat(timespec="seconds")  # v3.19
    res["gpu"] = gpus                                                         # v3.19: [{"name", "memory_mib"}], [] = CPU
    (a.out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"{VERSION} | {tag} | {a.image} | {a.arch} | {'native size' if a.native else f'{a.img_size}px'} | "
             f"aug {a.aug} | seed {a.seed} | selected stage {best['stage']} epoch {best['epoch']}",
             f"GPU {gpu_text(gpus)} | started {started.replace('T', ' ')[:19]} UTC | finished "
             f"{res['finished_utc'].replace('T', ' ')[:19]} UTC | {res['runtime_min']} min", ""]
    sets = ["val", "test", "test_logit_adjusted"]
    cols = [("accuracy", "Acc"), ("balanced_accuracy", "BalAcc"), ("macro_precision", "P-mac"),
            ("macro_recall", "R-mac"), ("macro_f1", "F1-mac"), ("weighted_f1", "F1-w"), ("mcc", "MCC"),
            ("cohen_kappa", "Kappa"), ("roc_auc_macro_ovr", "AUC"), ("pr_auc_macro", "PR-AUC")]
    fmt = lambda v: f"{v:>7.4f}" if isinstance(v, float) else f"{'—':>7}"
    lines += [f"{'':<20}{'n':>6} " + " ".join(f"{h:>7}" for _, h in cols)]
    lines += [f"{kk:<20}{res[kk]['n']:>6} " + " ".join(fmt(res[kk].get(c)) for c, _ in cols) for kk in sets]
    if "benign_vs_malware" in res["test"]:
        lines += ["", "Malware detection (malware = positive, benign = negative)",
                  f"{'':<20}{'DR':>7} {'FPR':>7} {'FNR':>7} {'Prec':>7} {'F1':>7} {'Acc':>7} {'AUC':>7}"]
        lines += [f"{kk:<20}" + " ".join(fmt(res[kk]["benign_vs_malware"][c]) for c in
                                         ("detection_rate", "false_positive_rate", "false_negative_rate", "precision", "f1",
                                          "accuracy", "roc_auc")) for kk in sets]
    lines += ["", classification_report(y_te, p_te, labels=range(k), target_names=classes, digits=4,
                                        zero_division=0),
              "confusion matrix (rows = true, columns = predicted)",
              "           " + " ".join(f"{c[:6]:>7}" for c in classes)]
    lines += [f"{c[:10]:<11}" + " ".join(f"{v:>7}" for v in r)
              for c, r in zip(classes, confusion_matrix(y_te, p_te, labels=range(k)))]
    (a.out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n[+] Done after {res['runtime_min']} min: {a.out_dir}")


if __name__ == "__main__":
    main()