#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_deepgray.py v1.4 — the training of the DeepGray paper, for BODMAS-8 with a random split and EfficientNetV2-B0.

    Polsani, Jiang & Liu (2024), "DeepGray: Malware classification using grayscale images with deep learning".

v1.4 (the v1.3 run, aug-split seed 1, again had its best val macro-F1 at epoch 50 of 50, with a constant learning rate):
  - ReduceLROnPlateau: the learning rate is multiplied by 0.2 after 2 epochs without a better val macro-F1
    (--reduce-lr-patience 2, --reduce-lr-factor 0.2; the values of DeepGray_8Step_Clean_Pipeline.ipynb, which watches val
    accuracy; here the metric the best epoch is chosen by). The paper names no schedule. --reduce-lr-patience 0 = v1.3.
  - history.csv has a column lr (the learning rate of every epoch); the [val] line of every epoch shows it.
  Runs made with v1.0 – v1.3 used a constant learning rate.

v1.3 (after the first run, aug-split seed 1: the best val macro-F1 was still rising at epoch 50 of 50, train and val accuracy
about equal, i.e. the model had not finished learning):
  - --momentum 0 -> 0.9, the usual value with SGD (the paper gives none). With lr 0.01 a step is then about 10 x longer.
  - --label-smoothing 0.1 -> 0.0 (Keras default and train.py v3.21; the paper uses smoothing but gives no value).
  - The augmentation no longer drops a transformed image identical to an image already in the set (SHA-256 of the pixels, as
    in train.py): the paper names no such step. No image is read before training any more; "skipped_identical" is gone from
    config.json / metrics.json. With the same seed and no identical image, the parts are the same as with v1.2.
  - metrics.json "test_subsets" and a table in report.txt: the test scores of the images whose file has a version in train
    (with aug-split: a leak) and of the others, and of the original images and the p4m transforms.
  - imports re and sys removed (unused).
  Runs made with v1.2 used momentum 0 and label smoothing 0.1 (config.json keeps the values of every run).

v1.2 brings the defaults as close to the paper as its text allows; where the paper gives no value, the Keras default or
train.py's value is used (train.py's where the two differ and a comparison with train.py runs depends on it):
  - --class-counts paper (new, default): the classes get the image counts of the paper's Figure 2 (trojan 3020, worm 3010,
    backdoor 2275, dropper 2259, ransomware 2236, benign 2805, downloader 2305, virus 1262). A class with more files is cut down
    to its count by a seeded random draw (the paper's data selection), a class with fewer is augmented up to it (at most 8
    versions per file; a class that cannot reach its count is flagged in the output). --class-counts balance = the v1.1 rule.
  - --order now defaults to aug-split (the paper's order); it was required before.
  - --class-weight balanced -> none (the paper balances by augmentation and names no class weights).
  - report.txt starts with the test scores in the layout of the paper's Table 1.
  Not changed: --backbone-preprocessing off (see v1.1), --lr 0.01, momentum 0, label smoothing 0.1, --stochastic-depth off and
  --batch-size 16 (train.py), the callback (ValMonitor), p4m augmentation.

v1.1 changes two defaults (everything else is the same as v1.0):
  - --backbone-preprocessing on -> off. With "on" the pixels were divided by 255 twice: once in the input pipeline ([0, 1], the
    paper) and once more by the backbone's Rescaling(1/255), followed by the ImageNet normalisation. Every image then reached the
    frozen backbone as an almost constant array (about -2.1 ± 0.02), and the Conv2D weights would have had to grow ~100 times to
    undo it. With "off" the backbone gets the Conv2D output of the [0, 1] image directly (values of order ±1, the range the
    ImageNet weights were trained on). "on" is still available to reproduce v1.0 runs.
  - --lr 0.001 -> 0.01, the Keras default of SGD (the paper gives no value; the momentum already used the Keras default, 0).
  Runs made with v1.0 used on / 0.001 (config.json keeps "backbone_preprocessing" and "lr" of every run).

A copy of train.py v3.21 (the group's script) changed to do what the paper describes for its EfficientNetV2B0 model. Where the
paper says nothing, or nothing precise, the script uses the Keras default or, where Keras has none, what train.py v3.21 does.
Every choice, with its source:

  Item                      Here                                                            Source
  ------------------------  --------------------------------------------------------------  -----------------------------------------
  order of augmentation     --order aug-split (default): augmentation of the WHOLE set,      paper ("We first divided the augmented and
  and split                 then the split (copies of one file can be in train, val, test)   preprocessed dataset into training,
                            --order split-aug: the split, then augmentation of the train     validation, and testing sets")
                            part only (val and test keep real images)                        train.py (⑤ then ⑥)
  split                     random inside every class, 60 / 20 / 20, seed --data-seed        ratio: paper · method: train.py random_split
  images per class          the counts of Figure 2: larger classes cut down by a seeded      paper (Figure 2, section Data Augmentation)
                            random draw, smaller ones augmented up (--class-counts paper)    · how the files were chosen is not given
  augmentation method       p4m rotations and reflections, at most 7 per image; identical    not named in the paper (it cites Perez &
                            images are not checked for (v1.3)                                Wang 2017) -> train.py; no check (paper)
  pixel values              divided by 255 (16 bits: 65535) -> [0, 1]                        paper ("scale pixel values to a range of [0, 1]")
  grayscale -> 3 channels   Lambda layer in the model, the channel concatenated 3 times      paper
  Conv2D after the Lambda   Conv2D, 3 filters (the backbone needs 3 channels), kernel 3 x 3   paper (layer) · size not given: kernel
                            (--conv-kernel), other settings Keras defaults (stride 1,        --conv-kernel; the rest Keras defaults
                            padding "valid", no activation)
  backbone                  keras.applications.EfficientNetV2B0, ImageNet weights, no top,   paper
                            FROZEN for the whole training (no fine-tuning stage)
  backbone preprocessing    include_preprocessing=False (v1.1): the backbone gets the        not stated · v1.0 used True (Keras default,
                            Conv2D output as it is, no second division by 255                train.py), which divided by 255 twice
                            (--backbone-preprocessing on = v1.0)
  stochastic depth          rate 0 (--stochastic-depth off); library = the Keras default,     not stated -> train.py v3.21 (off)
                            drop_connect_rate 0.2, which acts in training even when frozen
  head                      GlobalAveragePooling2D -> Dense 128 ReLU -> Dropout 0.3 ->       paper ("identical to those in the
                            Dense softmax                                                    InceptionV3 Model")
  optimizer                 SGD                                                              paper
  learning rate, momentum   0.01 (--lr), momentum 0.9 (--momentum)                           not stated -> lr: Keras default of SGD
                                                                                             (v1.0: 0.001) · momentum: the usual value
                                                                                             (v1.0 – v1.2: 0, Keras default; the model
                                                                                             had not converged after 50 epochs)
  learning rate schedule    x0.2 after 2 epochs without a better val macro-F1                not stated -> DeepGray_8Step_Clean_Pipeline
                            (--reduce-lr-patience, --reduce-lr-factor; ReduceLROnPlateau)    .ipynb (v1.0 – v1.3: constant)
  epochs                    50 (--epochs)                                                    paper
  callbacks                 val macro-F1 every epoch, the best weights restored at the end,  "callbacks" not named -> train.py
                            no early stopping (--patience 0)                                 (ValMonitor, v3.21)
  loss                      categorical cross-entropy, label smoothing 0.0                   paper (smoothing on) · value not given ->
                            (--label-smoothing)                                              0.0, Keras default and train.py v3.21
                                                                                             (v1.0 – v1.2: 0.1)
  class weights             none (--class-weight)                                            not stated; the paper balances by
                                                                                             augmentation (v1.1: balanced)
  batch size                16 (--batch-size)                                                not stated -> train.py (Keras default: 32)
  seeds                     --seed (training) and --data-seed (split, choices of the limit)  not stated -> train.py
  image size                the stored size of the image set (--img-size to resize, area)    paper: 512 x 512 after PCA (made by the
                                                                                             image script, not here) -> train.py

Data: no manifest. The table is the image folder <data-root>/<image-dir>/<class_label>/<sample_id>.png (BODMAS-8 classes).
Every image given to the model is listed in image_list.csv (sample_id, class_label, split, transform); with --order aug-split
val and test hold transformed images too, and predictions_{val,test}.csv have a column transform.

Outputs (--out-dir): config.json, image_list.csv, architecture.txt, history.csv, best.keras, metrics.json, report.txt,
                     predictions_{val,test}.csv, curves.png, confusion_matrix_{val,test}.png, per_class_f1.png

  python train_deepgray.py --data-root data --image gray --image-dir bodmas_pca_paper --out-dir runs/aug_split      (the paper)
  python train_deepgray.py --order split-aug --data-root data --image gray --image-dir bodmas_pca_paper --out-dir runs/split_aug
"""
import argparse
import collections
import functools
import hashlib
import json
import math
import platform
import struct
import subprocess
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
VERSION = "train_deepgray.py v1.4"
BASED_ON = "train.py v3.21"
ARCH = "EfficientNetV2B0"
ORDERS = {"aug-split": "augmentation of the whole set, then the split (the paper)",
          "split-aug": "the split, then augmentation of the train part only (train.py)"}
# v1.2 · images per class after data selection and augmentation: Figure 2 (right) and the section Data Augmentation of the paper
PAPER_COUNTS = {"trojan": 3020, "worm": 3010, "backdoor": 2275, "dropper": 2259, "ransomware": 2236, "benign": 2805,
                "downloader": 2305, "virus": 1262}



# name -> (default folder, channels, native size, bits per channel)
IMAGES = {"gray": ("dataset8_grayscale_512", 1, 512, 8),
          "rgb": ("dataset8_rgb_512", 3, 512, 8),
          "gray256": ("dataset8_gray_256", 1, 256, 8),
          "rgb256": ("dataset8_rgb_256", 3, 256, 8),
          "gem": ("dataset8_gem", 3, 256, 16),
          "gray256full": ("dataset8_gray_256_full", 1, 256, 8)}  # not deduplicated (own manifest)
_ALT_DIRS = {"gem": ("bodmas_gem",)}                            # other folder names of the same image type (the top folder of bodmas_gem.zip)


# ----------------------------------------------------------------------------- augmentation: p4m (verbatim from train.py v3.21)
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


# ----------------------------------------------------------------------------- image table, class balancing by augmentation (verbatim from train.py v3.21)
_ORDER = ["class_label", "sample_id"]                           # the row order every seeded draw below works in


def scan_images(folder):
    """The table of an image folder <folder>/<class_label>/<sample_id>.png (used when no --manifest is given)."""
    rows = [(p.stem, d.name) for d in sorted(folder.iterdir()) if d.is_dir() for p in sorted(d.glob("*.png"))] \
        if folder.is_dir() else []
    if not rows:
        raise SystemExit(f"[x] No image <class_label>/<sample_id>.png found in {folder}. Check --data-root / --image-dir.")
    return pd.DataFrame(rows, columns=["sample_id", "class_label"])
_BALANCE_CASES = [TRANSFORMS.index(t) for t in sorted(_NON_ID, key=P4M.get)]


def balance_by_augmentation(train, files_per_class, a, targets=None):
    """v1.2 · targets = {class: number of images wanted}: a class with fewer images than its target gets target − n new images
    (at most 7 per image), the others are left as they are; a.aug_balance and a.aug_cap are not used then.
    Without targets, the function of train.py v3.21:
    v3.8 · Step ⑥ of the notebook Bodmas_8_Random_V2 (deepgray/balance.py + augment.augment_train with the p4m cases),
    without writing images: the train rows of the classes with fewer than a.aug_balance files are repeated with a
    column `t` = index into TRANSFORMS of the g(m, r) the input pipeline applies (original rows: t = 0).
    Limit a.aug_cap ("largest" = train originals of the largest class, an int, or "none"): a class that would exceed it
    gets limit − n new images instead of 7n; every original gets the same number of transforms (± 1; which originals get
    one more is drawn with a.data_seed) taken in a seeded random order. Rows are handled in class, sample_id order.
    v1.3: no image is read and no transform is dropped: train.py v3.21 dropped a transformed image whose pixels equal an image
    already in the set (SHA-256); the paper names no such step.
    Returns (train table with the column t, report dict)."""
    tr = train.sort_values(_ORDER, kind="stable").reset_index(drop=True).assign(t=0)
    if targets is not None:                                     # v1.2: the class counts of the paper
        counts = tr["class_label"].value_counts()
        flagged = sorted(c for c, n in counts.items() if n < targets[c])
        rule = "classes with fewer images than their count in the paper (Figure 2)"
    elif a.aug_balance == "mean":                               # v3.13: chosen on the train part alone
        counts = tr["class_label"].value_counts()
        mean = float(counts.mean())
        flagged = sorted(c for c, n in counts.items() if n < mean)
        rule = f"classes with fewer train images than the mean of the classes ({mean:.1f})"
    else:
        flagged = sorted(c for c, n in files_per_class.items() if n < a.aug_balance)
        rule = f"classes with fewer than {a.aug_balance} files"
    sub = tr[tr["class_label"].isin(flagged)]
    if targets is not None:
        limit = dict(targets)                                   # v1.2: one limit per class
    else:
        limit = (None if a.aug_cap == "none" else int(tr["class_label"].value_counts().max()) if a.aug_cap == "largest"
                 else int(a.aug_cap))
    sel_rng = np.random.default_rng([a.data_seed, 6])           # drawn only for a class the limit cuts
    n_cases, plan, per_class = len(_BALANCE_CASES), {}, {}
    for label, group in sub.groupby("class_label"):
        idx = group.index.to_numpy()
        full = len(idx) * n_cases
        lim = limit[label] if isinstance(limit, dict) else limit
        allowed = full if lim is None else max(0, min(full, lim - len(idx)))
        per_class[label] = {"originals": len(idx), "new_without_cap": full, "new_allowed": allowed, "cut": allowed < full}
        if targets is not None:
            per_class[label]["target"] = int(targets[label])
        if allowed < full:
            base, extra = divmod(allowed, len(idx))
            plus = set(sel_rng.choice(idx, extra, replace=False).tolist()) if extra else set()
            for i in idx:
                plan[i] = (base + (1 if i in plus else 0), sel_rng.permutation(n_cases).tolist())

    new = []                                                    # v1.3: no check for identical images (the paper names none)
    for i in sub.index:
        target, order = plan.get(i, (None, range(n_cases)))
        for c in list(order)[:target]:                          # target None = all 7 transforms
            new.append((i, _BALANCE_CASES[c]))
    if new:
        src, t = zip(*new)
        tr = pd.concat([tr, tr.loc[list(src)].assign(t=list(t))], ignore_index=True)
    after = tr["class_label"].value_counts()
    for label, d in per_class.items():
        d["train_after"] = int(after[label])
        d["new_made"] = d["train_after"] - d["originals"]
    return tr, {"threshold": "paper counts" if targets is not None else a.aug_balance, "rule": rule, "classes": flagged,
                "cap": "paper counts" if targets is not None else a.aug_cap, "limit": limit, "data_seed": a.data_seed,
                "transforms": [TRANSFORMS[c] for c in _BALANCE_CASES], "per_class": per_class}


# ----------------------------------------------------------------------------- utilities, scores, validation callback, figures (verbatim from train.py v3.21)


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


class ValMonitor(keras.callbacks.Callback):
    """Validation once per epoch: macro-F1 (ties -> val loss), keeps the best weights, early stopping if patience > 0, restores at stage end.
    v1.4: learning rate x lr_factor after lr_patience epochs without a better val macro-F1 (the rule of Keras ReduceLROnPlateau,
    on the metric the best epoch is chosen by); lr_patience 0 = constant learning rate."""

    def __init__(self, ds, y, k, patience, ls, stage, best=None, lr_patience=0, lr_factor=0.2):
        super().__init__()
        self.ds, self.y, self.k, self.patience, self.ls, self.stage = ds, y, k, patience, ls, stage
        self.best = best or {"f1": -1.0, "loss": math.inf, "w": None, "stage": None, "epoch": 0}
        self.wait, self.rows = 0, []
        self.lr_patience, self.lr_factor, self.lr_wait = lr_patience, lr_factor, 0

    def on_epoch_end(self, epoch, logs=None):
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))   # the learning rate of this epoch
        prob = self.model.predict(self.ds, verbose=0)
        p = prob.argmax(1)
        t = np.eye(self.k)[self.y] * (1 - self.ls) + self.ls / self.k
        loss = float(-np.mean(np.sum(t * np.log(np.clip(prob, 1e-7, 1)), axis=1)))
        f1 = float(f1_score(self.y, p, average="macro", labels=range(self.k), zero_division=0))
        better = f1 > self.best["f1"] + 1e-4 or (abs(f1 - self.best["f1"]) <= 1e-4 and loss < self.best["loss"])
        if better:
            self.best = {"f1": f1, "loss": loss, "w": self.model.get_weights(), "stage": self.stage, "epoch": epoch + 1}
            self.wait = self.lr_wait = 0
        else:
            self.wait += 1
            self.lr_wait += 1
        self.rows.append({"stage": self.stage, "epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()},
                          "val_loss": loss, "val_accuracy": float(np.mean(p == self.y)), "val_macro_f1": f1, "lr": lr})
        print(f"  [val] stage {self.stage} epoch {epoch + 1}: macro-F1 {f1:.4f} | loss {loss:.4f} | lr {lr:.3g}"
              + ("  <- best" if better else ""))
        if self.patience > 0 and self.wait >= self.patience:                    # v3.21: patience 0 = no early stopping
            self.model.stop_training = True
        elif self.lr_patience > 0 and self.lr_wait >= self.lr_patience:         # v1.4: ReduceLROnPlateau
            self.model.optimizer.learning_rate = lr * self.lr_factor
            self.lr_wait = 0
            print(f"  [val] learning rate {lr:.3g} -> {lr * self.lr_factor:.3g} ({self.lr_patience} epochs without a better val macro-F1)")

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


def logit_adjust(prob, prior, tau):
    """p_j ∝ p_j / prior_j^tau (Menon et al., 2021); tau = 0 means no adjustment."""
    q = np.log(np.clip(prob, 1e-12, 1)) - tau * np.log(prior)
    q = np.exp(q - q.max(axis=1, keepdims=True))
    return q / q.sum(axis=1, keepdims=True)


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


# ----------------------------------------------------------------------------- data preparation: split and augmentation in the paper's order or train.py's

def random_split(df, ratio, seed, order=_ORDER):
    """train / val / test inside every class (train.py random_split; `order` = the row order the draw works in): classes in name
    order, rows in `order`, ONE generator seeded by `seed` shuffles class after class; n_val = round(n·ratio[1]),
    n_test = round(n·ratio[2]), the rest is train. Returns a Series aligned with df."""
    rng = np.random.default_rng(seed)
    part = pd.Series("", index=df.index, dtype=object)
    for _, group in df.sort_values(list(order), kind="stable").groupby("class_label"):
        n = len(group)
        n_val, n_test = round(n * ratio[1]), round(n * ratio[2])
        n_train = n - n_val - n_test
        idx = rng.permutation(group.index.to_numpy())
        part.loc[idx[:n_train]] = "train"
        part.loc[idx[n_train:n_train + n_val]] = "val"
        part.loc[idx[n_train + n_val:]] = "test"
    return part


def load_table(a):
    """The image folder as a table: sample_id, class_label, y (class index, classes in name order), img_path. Returns (table, classes)."""
    df = scan_images(a.data_root / a.image_dir)
    classes = sorted(df["class_label"].unique())
    df["y"] = df["class_label"].map({c: i for i, c in enumerate(classes)})
    return df.assign(img_path=image_paths(df, a)), classes


def limit_rows(df, a):
    """--limit-per-split (smoke tests only, as in train.py): the first N rows of every part after a shuffle with --seed."""
    df = df.sample(frac=1.0, random_state=a.seed)
    return df[df.groupby("part").cumcount() < a.limit_per_split]


def select_files(df, targets, seed):
    """v1.2 · The paper's data selection: a class with more files than its count in the paper (Figure 2, after augmentation) keeps
    that many files, drawn at random (seeded by `seed`, rows in class, sample_id order); the other classes keep all their files.
    Returns (table, {class: {"files", "kept"}})."""
    rng = np.random.default_rng([seed, 5])
    keep, report = [], {}
    for label, group in df.sort_values(_ORDER, kind="stable").groupby("class_label"):
        idx = group.index.to_numpy()
        if len(idx) > targets[label]:
            idx = np.sort(rng.choice(idx, targets[label], replace=False))
        keep.append(idx)
        report[label] = {"files": len(group), "kept": len(idx)}
    return df.loc[np.concatenate(keep)], report


def make_parts(df, a):
    """Data selection, then steps ⑤ and ⑥ in the order of --order. Returns (parts, balance report or None, text of the split, selection
    report or None).
    parts = {"train", "val", "test"} -> table with the column t = index into TRANSFORMS of the g(m, r) applied to the row (0 = original).
    --class-counts paper (v1.2): first the classes above their count in the paper are cut down to it (select_files); the augmentation then
               brings every class below its count up to it (at most 8 versions per file). With split-aug the train part is brought
               up to the paper's count x the train ratio.
    split-aug: random split of the files (60 / 20 / 20 inside every class), then balance_by_augmentation on the train part (train.py).
    aug-split: balance_by_augmentation on the whole set (the classes and the limit are decided on all images), then the random split of
               the rows (file, transform) inside every class: the versions of one file can land in different parts (the paper's order)."""
    ratio = " / ".join(f"{r:g}" for r in a.split_ratio)
    info, selection, targets = None, None, None
    if a.class_counts == "paper":
        odd = sorted(set(df["class_label"]) ^ set(PAPER_COUNTS))
        if odd:
            raise SystemExit(f"[x] --class-counts paper needs exactly the 8 classes of the paper {sorted(PAPER_COUNTS)}; these differ: {odd}. "
                             "Use --class-counts balance for other classes.")
        targets = PAPER_COUNTS
        df, selection = select_files(df, targets, a.data_seed)
    augment = targets is not None or a.aug_balance
    if a.order == "split-aug":
        df = df.assign(part=random_split(df, a.split_ratio, a.data_seed))
        if a.limit_per_split:
            df = limit_rows(df, a)
        parts = {s: df[df["part"] == s].reset_index(drop=True).assign(t=0) for s in ("train", "val", "test")}
        if augment:
            tr_targets = {c: round(n * a.split_ratio[0]) for c, n in targets.items()} if targets else None
            parts["train"], info = balance_by_augmentation(parts["train"].drop(columns="t"), df["class_label"].value_counts(), a, tr_targets)
        text = f"random split made by the script (ratio {ratio} inside every class, seed {a.data_seed}), then augmentation of the train part"
    else:
        if augment:
            full, info = balance_by_augmentation(df, df["class_label"].value_counts(), a, targets)
            info["rule"] = info["rule"].replace("train images", "images (whole set, before the split)")
        else:
            full = df.sort_values(_ORDER, kind="stable").reset_index(drop=True).assign(t=0)
        full = full.assign(part=random_split(full, a.split_ratio, a.data_seed, order=(*_ORDER, "t")))
        if a.limit_per_split:
            full = limit_rows(full, a)
        parts = {s: full[full["part"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
        text = (f"augmentation of the whole set, then random split made by the script (ratio {ratio} inside every class, rows = "
                f"file + transform, seed {a.data_seed})")
    parts = {s: p.drop(columns="part", errors="ignore") for s, p in parts.items()}
    if selection:
        text = "files cut down to the class counts of the paper, then " + text
    return parts, info, text, selection


def split_sha256(parts):
    """SHA-256 of the list (part, class, file, transform) of a run: two runs with the same value have the same images in every part."""
    rows = sorted((s, r.class_label, r.sample_id, int(r.t)) for s, p in parts.items() for r in p.itertuples())
    return hashlib.sha256("\n".join(f"{s},{c},{i},{t}" for s, c, i, t in rows).encode()).hexdigest()


def shared_files(parts):
    """Files with a version (original or transform) in more than one part, and the images of each part whose file has a version in train."""
    where = collections.defaultdict(set)
    for s, p in parts.items():
        for sid in p["sample_id"]:
            where[sid].add(s)
    multi = {sid for sid, ss in where.items() if len(ss) > 1}
    in_train = {sid for sid, ss in where.items() if "train" in ss}
    return {"files_in_more_than_one_part": len(multi),
            "images_whose_file_is_in_train": {s: int(parts[s]["sample_id"].isin(in_train).sum()) for s in ("val", "test")}}


# ----------------------------------------------------------------------------- input pipeline and model
def make_ds(part, a, k, train=False, weights=None):
    """Input pipeline of one part: every row is read, its g(m, r) (column t) applied, the values scaled to [0, 1] (the paper); the model
    itself makes 3 channels of a grayscale image (Lambda layer)."""
    ch, src, bits = a.channels, a.src_size, a.bits
    paths = [str(a.data_root / p) for p in part["img_path"]]
    cols = (paths, part["y"].to_numpy(np.int32), part["t"].to_numpy(np.int32))
    if weights is not None:
        cols += (part["y"].map(dict(enumerate(weights))).to_numpy(np.float32),)

    def load(path, y, t, *sw):
        raw = tf.io.decode_png(tf.io.read_file(path), channels=ch, dtype=tf.uint16 if bits == 16 else tf.uint8)
        x = tf.ensure_shape(tf.cast(raw, tf.float32), [src, src, ch]) / float(2 ** bits - 1)   # the paper: pixel values in [0, 1]
        x = apply_transform(x, t)                                                              # t = 0: the image as stored
        if a.img_size != src:
            x = tf.image.resize(x, [a.img_size] * 2, method="area")
        return (x, tf.one_hot(y, k), *sw)

    ds = tf.data.Dataset.from_tensor_slices(cols)
    if train:
        ds = ds.shuffle(len(paths), seed=a.seed, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(a.batch_size).prefetch(tf.data.AUTOTUNE)


def gray_to_rgb(x):
    """The paper's Lambda layer: the grayscale channel concatenated three times."""
    return keras.ops.concatenate([x, x, x], axis=-1)


def build(a, k):
    """The paper's EfficientNetV2B0 model: Lambda (1 -> 3 channels) -> Conv2D -> frozen EfficientNetV2B0 -> GAP -> Dense 128 ReLU ->
    Dropout 0.3 -> Dense softmax. Returns (model, backbone)."""
    inp = keras.Input((a.img_size, a.img_size, a.channels), name="image")
    x = keras.layers.Lambda(gray_to_rgb, name="gray_to_3")(inp) if a.channels == 1 else inp
    x = keras.layers.Conv2D(3, a.conv_kernel, name="conv2d_input")(x)          # Keras defaults: stride 1, padding "valid", no activation
    base = keras.applications.EfficientNetV2B0(include_top=False, weights=None if a.weights == "none" else "imagenet",
                                                input_shape=tuple(x.shape[1:]),
                                                include_preprocessing=a.backbone_preprocessing == "on")
    if a.stochastic_depth == "off":                                            # train.py default: the backbone's stochastic depth at rate 0
        for layer in base.layers:
            if isinstance(layer, keras.layers.Dropout):
                layer.rate = 0.0
    base.trainable = False                                                     # the paper: a frozen backbone, the whole training
    x = base(x)
    x = keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = keras.layers.Dense(a.dense, activation="relu", name="dense_relu")(x)
    x = keras.layers.Dropout(a.dropout, name="head_dropout")(x)
    out = keras.layers.Dense(k, activation="softmax", dtype="float32", name="pred")(x)
    return keras.Model(inp, out, name="deepgray_efficientnetv2b0"), base


def architecture_text(model, base, a, k):
    """The layers of the model as built (the backbone is one row: it is built by the Keras library and frozen)."""
    lines = [f"{VERSION} (from {BASED_ON}) | {ARCH} = keras.applications.{ARCH} (Keras {keras.__version__}), include_top=False, weights "
             f"{a.weights}, include_preprocessing={a.backbone_preprocessing == 'on'} | input {a.img_size} x {a.img_size} x {a.channels} | {k} classes",
             "Polsani, Jiang & Liu (2024): Lambda -> Conv2D -> frozen EfficientNetV2B0 -> GlobalAveragePooling2D -> Dense 128 ReLU -> Dropout 0.3 -> Dense softmax",
             "",
             f"{'layer':<28}{'type':<22}{'output':>18}{'parameters':>13}{'trained':>12}"]
    for layer in model.layers:
        try:
            shape = "x".join(str(d) for d in layer.output.shape[1:])
        except (AttributeError, ValueError):
            shape = "?"
        trained = int(sum(np.prod(w.shape) for w in layer.trainable_weights))
        lines.append(f"{layer.name:<28}{type(layer).__name__:<22}{shape:>18}{layer.count_params():>13,}{trained:>12,}")
    n_drop = sum(isinstance(l, keras.layers.Dropout) for l in base.layers)
    trained = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    lines += ["", f"total parameters {model.count_params():,} | trained {trained:,} (Conv2D and head) | backbone frozen for the whole training"
              + (f"; its {n_drop} stochastic-depth Dropout layers are set to rate 0 (--stochastic-depth off)" if n_drop and a.stochastic_depth == "off" else "")]
    return "\n".join(lines) + "\n"


def run_stage(model, ds, epochs, opt, mon, ls):
    model.compile(optimizer=opt, loss=keras.losses.CategoricalCrossentropy(label_smoothing=ls), metrics=["accuracy"])
    model.fit(ds, epochs=epochs, callbacks=[mon], verbose=2)
    return mon


# ----------------------------------------------------------------------------- arguments
def parse_args(argv=None):
    """The options of a run, checked, with the values derived from them (channels, bits, stored size, image folder, model input size)."""
    ap = argparse.ArgumentParser(description="The DeepGray training (Polsani, Jiang & Liu, 2024) on BODMAS-8, random split, EfficientNetV2B0")
    ap.add_argument("--order", choices=list(ORDERS), default="aug-split",
                    help="aug-split = augmentation of the whole set, then the split (the paper, default since v1.2); "
                         "split-aug = the split, then augmentation of train (train.py)")
    ap.add_argument("--class-counts", choices=["paper", "balance"], default="paper",
                    help="paper = classes cut down / augmented to the counts of the paper's Figure 2 (default, v1.2); "
                         "balance = train.py's rule (--aug-balance, --aug-cap), as in v1.1")
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--image", choices=list(IMAGES), required=True)
    ap.add_argument("--image-dir", default=None, help="image folder name inside --data-root (default per --image)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--data-seed", type=int, default=42, help="seed of the split and of the choices under --aug-cap (train.py default 42)")
    ap.add_argument("--split-ratio", type=float, nargs=3, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"),
                    help="the paper: 0.6 0.2 0.2")
    ap.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--img-size", type=int, default=0, help="0 = the stored size of the images (no resize)")
    ap.add_argument("--src-size", type=int, default=0, help="size the images are stored at when it is not the size of the image type")
    ap.add_argument("--batch-size", type=int, default=16, help="not in the paper: train.py default 16 (Keras model.fit default: 32)")
    ap.add_argument("--conv-kernel", type=int, default=3, help="kernel size of the paper's Conv2D (size not in the paper)")
    ap.add_argument("--backbone-preprocessing", choices=["on", "off"], default="off",
                    help="off = the backbone gets the Conv2D output as it is (default since v1.1); on = include_preprocessing=True "
                         "(v1.0: the [0, 1] pixels are divided by 255 a second time)")
    ap.add_argument("--dense", type=int, default=128, help="units of the Dense ReLU layer of the head (the paper: 128)")
    ap.add_argument("--dropout", type=float, default=0.3, help="dropout of the head (the paper: 0.3)")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="the paper uses label smoothing without a value: 0.0 (Keras default and train.py v3.21) since v1.3; 0.1 up to v1.2")
    ap.add_argument("--stochastic-depth", choices=["library", "off"], default="off",
                    help="not in the paper: off = rate 0 (train.py v3.21 default); "
                         "library = the Keras default of EfficientNetV2B0 (drop_connect_rate 0.2)")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="none",
                    help="not in the paper: none (the paper balances the classes by augmentation; default since v1.2); v1.1 used balanced")
    ap.add_argument("--aug-balance", default="mean", metavar="N|mean",
                    help="--class-counts balance only. train.py: classes with fewer than N images (mean = fewer than the mean of the classes) "
                         "get the 7 non-identity g(m, r); 0 = off")
    ap.add_argument("--aug-cap", default="largest",
                    help="--class-counts balance only. train.py: limit of images per augmented class: 'largest', an integer, or 'none'")
    ap.add_argument("--epochs", type=int, default=50, help="the paper: 50")
    ap.add_argument("--lr", type=float, default=1e-2, help="learning rate of SGD (not in the paper: Keras default 0.01; v1.0 used 0.001)")
    ap.add_argument("--momentum", type=float, default=0.9,
                    help="momentum of SGD (not in the paper: 0.9, the usual value with SGD, default since v1.3; Keras default 0, used up to v1.2)")
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without a better val macro-F1; 0 = no early stopping (train.py v3.21)")
    ap.add_argument("--reduce-lr-patience", type=int, default=2,
                    help="not in the paper: learning rate x --reduce-lr-factor after N epochs without a better val macro-F1 "
                         "(ReduceLROnPlateau, as in DeepGray_8Step_Clean_Pipeline.ipynb; default 2 since v1.4); 0 = constant learning rate (v1.0 – v1.3)")
    ap.add_argument("--reduce-lr-factor", type=float, default=0.2, help="factor of --reduce-lr-patience (default 0.2)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mixed-precision", action="store_true")
    ap.add_argument("--no-plots", action="store_true", help="do not write the figures")
    ap.add_argument("--limit-per-split", type=int, default=0, help="for smoke tests ONLY")
    a = ap.parse_args(argv)
    a.arch = ARCH
    folder, a.channels, native_size, a.bits = IMAGES[a.image]
    if a.src_size < 0:
        raise SystemExit(f"[x] --src-size must be 0 or a positive integer, got {a.src_size}.")
    a.src_size = a.src_size or native_size
    if not a.image_dir and not (a.data_root / folder).is_dir():
        for alt in _ALT_DIRS.get(a.image, ()):
            if (a.data_root / alt).is_dir():
                folder = alt
                break
    a.image_dir = a.image_dir or folder
    a.img_size = a.img_size or a.src_size
    if a.aug_balance != "mean" and not a.aug_balance.isdigit():
        raise SystemExit(f"[x] --aug-balance must be an integer or 'mean', got {a.aug_balance!r}.")
    a.aug_balance = a.aug_balance if a.aug_balance == "mean" else int(a.aug_balance)
    if a.aug_cap not in ("largest", "none") and not a.aug_cap.isdigit():
        raise SystemExit(f"[x] --aug-cap must be 'largest', 'none' or an integer, got {a.aug_cap!r}.")
    if abs(sum(a.split_ratio) - 1) > 1e-9 or min(a.split_ratio) <= 0:
        raise SystemExit(f"[x] --split-ratio must be three positive numbers that add up to 1, got {a.split_ratio}.")
    if a.conv_kernel < 1 or a.conv_kernel >= a.img_size:
        raise SystemExit(f"[x] --conv-kernel must be between 1 and the image size, got {a.conv_kernel}.")
    if a.reduce_lr_patience < 0 or not 0 < a.reduce_lr_factor < 1:
        raise SystemExit(f"[x] --reduce-lr-patience must be 0 or more and --reduce-lr-factor between 0 and 1, got "
                         f"{a.reduce_lr_patience} and {a.reduce_lr_factor}.")
    if a.backbone_preprocessing == "on":                                       # v1.1: the v1.0 behaviour, kept only to reproduce it
        print("[!] --backbone-preprocessing on: the [0, 1] pixels are divided by 255 a second time inside the backbone; the frozen "
              "backbone sees an almost constant image (the v1.0 behaviour).")
    return a


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    gpus = gpu_devices()
    print(f"GPU: {gpu_text(gpus)} | started {started.replace('T', ' ')[:19]} UTC")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(a.seed)
    if a.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")

    # --- data: ⑤ split and ⑥ augmentation in the order of --order ---
    df, classes = load_table(a)
    k = len(classes)
    stored = collections.Counter(png_size(a.data_root / p) for p in df["img_path"])
    odd = {f"{w} x {h}": n for (w, h), n in stored.items() if (w, h) != (a.src_size, a.src_size)}
    if odd:
        raise SystemExit(f"[x] {sum(odd.values())} of {len(df)} images in {a.image_dir} are not stored at {a.src_size} x {a.src_size} "
                         f"(sizes found: {dict(sorted(odd.items(), key=lambda kv: -kv[1])[:5])}). Check --image / --image-dir / --src-size.")
    P, balance_info, split_source, selection = make_parts(df, a)
    if any(P[s].empty for s in P):
        raise SystemExit("[x] Every part needs at least one image, got " + " | ".join(f"{s} {len(P[s])}" for s in P))
    print(f"[*] data: {len(df)} files in {k} classes from the image folder {a.image_dir} (no manifest)")
    print(f"[*] order {a.order}: {ORDERS[a.order]}")
    print(f"[*] split: {split_source}")
    if selection:                                                              # v1.2: the class counts of the paper
        scope = "whole set" if a.order == "aug-split" else f"train part (paper count x {a.split_ratio[0]:g})"
        have = (pd.concat(P.values()) if a.order == "aug-split" else P["train"])["class_label"].value_counts()
        want = {c: (n if a.order == "aug-split" else round(n * a.split_ratio[0])) for c, n in PAPER_COUNTS.items()}
        print(f"[*] class counts of the paper ({scope}): class  files -> kept -> images (target)")
        for c in classes:
            print(f"      {c:<12}{selection[c]['files']:>7} ->{selection[c]['kept']:>6} ->{int(have.get(c, 0)):>6} ({want[c]})"
                  + ("  [!] below the target: at most 8 versions per file" if have.get(c, 0) < want[c] and not a.limit_per_split else ""))
    if balance_info:
        print(f"[*] class balancing by augmentation ({'whole set' if a.order == 'aug-split' else 'train only'}): {balance_info['rule']} = "
              + (", ".join(f"{c} {d['originals']} -> {d['train_after']}" + (" (cut by the limit)" if d["cut"] and "target" not in d else "")
                           for c, d in balance_info["per_class"].items()) or "none")
              + f" | limit {balance_info['limit']}")
    shared = shared_files(P)
    print(f"[*] files with a version in more than one part: {shared['files_in_more_than_one_part']} | val / test images whose file is also in train: "
          + " / ".join(str(v) for v in shared["images_whose_file_is_in_train"].values()))
    pd.concat([pd.DataFrame({"sample_id": P[s]["sample_id"], "class_label": P[s]["class_label"], "split": s,
                             "transform": [TRANSFORMS[t] for t in P[s]["t"]]}) for s in P]
              ).to_csv(a.out_dir / "image_list.csv", index=False)
    cnt = np.bincount(P["train"]["y"], minlength=k)
    cw = cnt.sum() / (k * np.maximum(cnt, 1)) if a.class_weight == "balanced" else np.ones(k)
    print(f"[*] fixed (split made by the script): train {len(P['train'])} | val {len(P['val'])} | test {len(P['test'])}")
    print("[*] class weight: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(classes, cw)))
    ds_tr = make_ds(P["train"], a, k, train=True, weights=cw)
    ds_va, ds_te = make_ds(P["val"], a, k), make_ds(P["test"], a, k)
    y_va, y_te = P["val"]["y"].to_numpy(), P["test"]["y"].to_numpy()

    aug_info = {"order": a.order, "order_desc": ORDERS[a.order], "class_counts": a.class_counts, "selection": selection,
                "paper_counts": PAPER_COUNTS if selection else None, "balance": balance_info,
                "p4m": {t: list(mr) for t, mr in P4M.items()}, "shared_files": shared}
    cfg = {"script": VERSION, "based_on": BASED_ON, "created": datetime.now().isoformat(timespec="seconds"),
           "args": {kk: str(v) if isinstance(v, Path) else v for kk, v in vars(a).items()},
           "manifest_sha256": None, "split_sha256": split_sha256(P),
           "data": split_source, "classes": classes, "protocol": f"fixed, {a.order}", "sizes": {s: len(P[s]) for s in P},
           "train_counts": dict(zip(classes, cnt.tolist())), "class_weight": dict(zip(classes, cw.tolist())),
           "augmentation": aug_info,
           "versions": {"python": platform.python_version(), "tensorflow": tf.__version__},
           "gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
           "gpu_devices": gpus, "started_utc": started}
    (a.out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- ⑦ training: one stage, frozen backbone, SGD ---
    model, base = build(a, k)
    (a.out_dir / "architecture.txt").write_text(architecture_text(model, base, a, k), encoding="utf-8")
    schedule = (f"x{a.reduce_lr_factor:g} after {a.reduce_lr_patience} epochs without a better val macro-F1" if a.reduce_lr_patience
                else "constant")
    print(f"\n--- Stage 1: backbone frozen, Conv2D and head trained, SGD lr={a.lr:g} ({schedule}) momentum={a.momentum:g}, {a.epochs} epochs ---")
    mon = run_stage(model, ds_tr, a.epochs, keras.optimizers.SGD(a.lr, momentum=a.momentum),
                    ValMonitor(ds_va, y_va, k, a.patience, a.label_smoothing, 1, lr_patience=a.reduce_lr_patience,
                               lr_factor=a.reduce_lr_factor), a.label_smoothing)
    rows, best = mon.rows, mon.best
    pd.DataFrame(rows).to_csv(a.out_dir / "history.csv", index=False)
    model.save(a.out_dir / "best.keras")
    print(f"[*] Selected: epoch {best['epoch']} (val macro-F1 {best['f1']:.4f})")

    # --- ⑧ ⑨ evaluation ---
    def predict(ds, part, name):
        prob = model.predict(ds, verbose=0)
        out = pd.DataFrame({"sample_id": part["sample_id"], "transform": [TRANSFORMS[t] for t in part["t"]], "true": part["class_label"],
                            "pred": [classes[i] for i in prob.argmax(1)]})
        out[[f"p_{c}" for c in classes]] = prob
        out.to_csv(a.out_dir / f"predictions_{name}.csv", index=False)
        return prob

    q_va, q_te = predict(ds_va, P["val"], "val"), predict(ds_te, P["test"], "test")
    p_te = q_te.argmax(1)
    res = {"protocol": "fixed", "order": a.order, "arch": a.arch, "sizes": {s: len(P[s]) for s in P},
           "augmentation": aug_info, "seed": a.seed, "data_seed": a.data_seed,
           "selected": {"stage": best["stage"], "epoch": best["epoch"], "val_macro_f1": best["f1"]},
           "val": summarize(y_va, q_va, classes), "test": summarize(y_te, q_te, classes)}
    in_train = set(P["train"]["sample_id"])                                    # v1.3: the test images by their relation to train
    masks = {"file_in_train": P["test"]["sample_id"].isin(in_train).to_numpy(),
             "file_not_in_train": ~P["test"]["sample_id"].isin(in_train).to_numpy(),
             "original": (P["test"]["t"] == 0).to_numpy(), "transformed": (P["test"]["t"] != 0).to_numpy()}
    res["test_subsets"] = {name: summarize(y_te[m], q_te[m], classes) for name, m in masks.items() if m.any()}
    print("[*] test subsets (n | accuracy | macro-F1): " + " · ".join(
        f"{name} {s['n']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f}" for name, s in res["test_subsets"].items()))
    prior = np.maximum(cnt, 1) / cnt.sum()
    taus = np.round(np.arange(-1.0, 2.01, 0.25), 2)
    f1s = [f1_score(y_va, logit_adjust(q_va, prior, t).argmax(1), average="macro", labels=range(k), zero_division=0) for t in taus]
    tau = float(max(zip(f1s, -np.abs(taus), taus))[2])
    res["logit_adjust"] = {"tau": tau, "val_macro_f1": float(max(f1s)), "grid": {str(t): float(f) for t, f in zip(taus, f1s)}}
    res["test_logit_adjusted"] = summarize(y_te, logit_adjust(q_te, prior, tau), classes)
    print(f"[*] Logit adjustment: tau = {tau} (val macro-F1 {max(f1s):.4f}) -> test macro-F1 "
          f"{res['test_logit_adjusted']['macro_f1']:.4f}")
    if not a.no_plots:
        save_plots(a.out_dir, rows, best, classes, {"val": (y_va, q_va.argmax(1)), "test": (y_te, p_te)})
    res["runtime_min"] = round((time.time() - t0) / 60, 1)
    res["started_utc"], res["finished_utc"] = started, datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["gpu"] = gpus
    (a.out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"{VERSION} | fixed, {a.order} | {a.image} | {a.arch} | {a.img_size}px | seed {a.seed} | data seed {a.data_seed} | "
             f"selected epoch {best['epoch']}",
             f"GPU {gpu_text(gpus)} | started {started.replace('T', ' ')[:19]} UTC | finished "
             f"{res['finished_utc'].replace('T', ' ')[:19]} UTC | {res['runtime_min']} min", ""]
    t = res["test"]                                                            # v1.2: the layout of the paper's Table 1 (EfficientNetV2B0: 0.93 everywhere)
    lines += ["Table 1 of the paper (test)",
              f"{'':<10}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}",
              f"{'Macro':<10}{t['accuracy']:>10.4f}{t['macro_precision']:>11.4f}{t['macro_recall']:>9.4f}{t['macro_f1']:>9.4f}",
              f"{'Weighted':<10}{'':>10}{t['weighted_precision']:>11.4f}{t['weighted_recall']:>9.4f}{t['weighted_f1']:>9.4f}", ""]
    subset_text = {"file_in_train": "file has a version in train", "file_not_in_train": "file has no version in train",
                   "original": "original images", "transformed": "p4m transforms"}
    lines += ["Test subsets (v1.3; with aug-split a test image whose file has a version in train is a leak)",
              f"{'':<32}{'n':>6}{'Acc':>9}{'F1-mac':>9}"]
    lines += [f"{subset_text[name]:<32}{s['n']:>6}{s['accuracy']:>9.4f}{s['macro_f1']:>9.4f}" for name, s in res["test_subsets"].items()]
    lines += [""]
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
    lines += ["", classification_report(y_te, p_te, labels=range(k), target_names=classes, digits=4, zero_division=0),
              "confusion matrix (rows = true, columns = predicted)",
              "           " + " ".join(f"{c[:6]:>7}" for c in classes)]
    lines += [f"{c[:10]:<11}" + " ".join(f"{v:>7}" for v in r)
              for c, r in zip(classes, confusion_matrix(y_te, p_te, labels=range(k)))]
    (a.out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n[+] Done after {res['runtime_min']} min: {a.out_dir}")


if __name__ == "__main__":
    main()
