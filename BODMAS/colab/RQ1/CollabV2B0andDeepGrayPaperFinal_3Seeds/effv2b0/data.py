# -*- coding: utf-8 -*-
"""Read the images of output_stage1 (the result of Stage 1) and feed them to the backbone.

Expected directory structure (already split into train/val/test), TWO LAYOUTS ARE ACCEPTED and they may differ between splits:

    (1) by class:   <data>/<split>/<class name>/*.png | *.jpg | *.jpeg
    (2) flat:       <data>/<split>/*.png  + labels in <data>/<split>_labels.csv (columns file_name, label)
                    (the "blind test" of Stage 1: anonymized file names, no label revealed)

Stage 1 (deepgray) exports train by class and val/test flat by default, so layout (2) is used for val/test.

- A 1-channel grayscale image is automatically replicated to 3 channels. The image must be exactly 512x512, otherwise an error is
  raised with the file name (or it is resized if resize=True is passed). No silent resize, because the DeepGray pipeline already
  brings the images to 512x512 and resizing again would distort the data without anyone noticing.
- Class order = alphabetical order of the folder names in train/ (fixed, the same in every split).
- This module only READS data. There is no online augmentation, class weighting or training here.
"""
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

import tensorflow as tf

from .config import DEFAULT_INPUT_SHAPE, INPUT_RANGES, SEED

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")                     # case-insensitive
_STRUCTURE_HINT = ("Expected structure:\n  <data>/train/<class name>/*.png|jpg\n"
                   "  <data>/val/<class name>/...  (or <data>/val/*.png + <data>/val_labels.csv)\n"
                   "  <data>/test/<class name>/... (or <data>/test/*.png + <data>/test_labels.csv)")


class DataError(ValueError):
    """Data with a wrong structure, missing classes, corrupt images or a wrong size."""


def _root(data_dir):
    if data_dir is None:
        raise DataError("data_dir was not specified (the output_stage1 folder containing train/val/test).")
    return Path(data_dir)


# =====================================================================================
# Listing and statistics
# =====================================================================================
def _read_labels_csv(split_dir, csv_path, ignored):
    """Flat layout: read <split>_labels.csv (file_name, label) -> {class name: [Path, ...]} (sorted by class name and file name)."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"file_name", "label"} <= set(rows[0]):
        raise DataError(f"{csv_path.name} must have the columns file_name and label (and at least one row).")
    by_class, seen = {}, set()
    for r in rows:
        p = split_dir / r["file_name"]
        if not p.is_file():
            raise DataError(f"{csv_path.name} lists '{r['file_name']}' but it is not in {split_dir}.")
        by_class.setdefault(r["label"].strip(), []).append(p)
        seen.add(p.name)
    extra = sum(1 for f in split_dir.iterdir() if f.is_file() and f.name not in seen)
    if extra:
        ignored["<files without a label in the csv>"] += extra
    return {name: sorted(fs) for name, fs in sorted(by_class.items())}


def list_data(data_dir=None, splits=SPLITS):
    """Scan the data directory and check its structure.

    Args:
        data_dir: root directory containing train/val/test (for example output_stage1 of Stage 1).
        splits: the splits that must exist.
    Returns:
        (files, ignored):
          files: {split: {class name: [Path, ...]}} (sorted by name).
          ignored: Counter of ignored files/folders (unusual extensions such as .ini, .db, sub-folders).
    Raises:
        DataError: a missing folder, a split without any class, splits with different sets of classes, or a class
        without any image in a split.
    """
    root = _root(data_dir)
    if not root.is_dir():
        raise DataError(f"Data directory not found: {root}\n{_STRUCTURE_HINT}")
    files, ignored = {}, Counter()
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            raise DataError(f"Folder '{split}' is missing in {root}\n{_STRUCTURE_HINT}")
        class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        if not class_dirs:
            csv_path = root / f"{split}_labels.csv"
            if not csv_path.is_file():
                raise DataError(f"'{split_dir}' has no class folder yet and {csv_path.name} was not found "
                                f"(one sub-folder per class is needed, or the flat layout with a labels file).\n{_STRUCTURE_HINT}")
            files[split] = _read_labels_csv(split_dir, csv_path, ignored)
            continue
        files[split] = {}
        for d in class_dirs:
            class_files = []
            for f in sorted(d.iterdir()):
                if f.is_dir():
                    ignored["<sub-folder>"] += 1   # not scanned recursively
                elif f.suffix.lower() in IMAGE_SUFFIXES:
                    class_files.append(f)
                else:
                    ignored[f.suffix.lower() or f.name] += 1
            files[split][d.name] = class_files

    class_names = list(files[splits[0]])
    for split in splits[1:]:
        other = list(files[split])
        if other != class_names:
            raise DataError(
                f"The set of classes of '{split}' differs from '{splits[0]}': missing {sorted(set(class_names) - set(other))}, "
                f"extra {sorted(set(other) - set(class_names))}.")
    for split, classes in files.items():
        empty = [name for name, fs in classes.items() if not fs]
        if empty:
            raise DataError(f"Split '{split}' has classes that contain no image: {empty}")
    return files, ignored


def print_statistics(data_dir=None, splits=SPLITS):
    """Print the table of the number of images per class and split, and the class imbalance in train.

    Returns:
        dict {split: {class name: number of images}}.
    """
    files, ignored = list_data(data_dir, splits)
    counts = {s: {name: len(fs) for name, fs in classes.items()} for s, classes in files.items()}
    classes = list(files[splits[0]])
    print(f"Data: {_root(data_dir)}")
    print(f"{'class':<16}" + "".join(f"{s:>9}" for s in splits) + f"{'total':>9}")
    print("-" * (16 + 9 * (len(splits) + 1)))
    for name in classes:
        per_split = [counts[s][name] for s in splits]
        print(f"{name:<16}" + "".join(f"{n:>9,}" for n in per_split) + f"{sum(per_split):>9,}")
    totals = [sum(counts[s].values()) for s in splits]
    print("-" * (16 + 9 * (len(splits) + 1)))
    print(f"{'Total':<16}" + "".join(f"{n:>9,}" for n in totals) + f"{sum(totals):>9,}")
    if "train" in counts:
        n = list(counts["train"].values())
        if max(n) == min(n):
            print("Train is balanced: every class has the same number of images.")
        else:
            print(f"Class imbalance in train: largest / smallest class = {max(n) / min(n):.1f}x "
                  f"({max(counts['train'], key=counts['train'].get)} / {min(counts['train'], key=counts['train'].get)})")
    if ignored:
        print("Ignored (not .png/.jpg/.jpeg images): "
              + ", ".join(f"{k} x{v}" for k, v in ignored.items()))
    return counts


# =====================================================================================
# Reading images and creating the tf.data.Dataset
# =====================================================================================
def _decode(path, size, input_range, resize):
    """Read one image as float32 (H, W, 3).

    A grayscale image is replicated to 3 channels. input_range "0_1" divides by 255; "0_255" keeps the values.
    If resize=False and the image has the wrong size, an error is raised whose message includes the file path.
    """
    h, w = size
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    if resize:
        image = tf.image.resize(image, [h, w], method="bilinear")
    else:
        correct = tf.reduce_all(tf.equal(tf.shape(image)[:2], [h, w]))
        assertion = tf.Assert(correct, ["Wrong image size, expected", h, "x", w, "- file:", path,
                                        "- actual size:", tf.shape(image)[:2]], summarize=8)
        with tf.control_dependencies([assertion]):
            image = tf.identity(image)
    image = tf.cast(image, tf.float32)
    if input_range == "0_1":
        image = image / 255.0
    image.set_shape([h, w, 3])
    return image


def list_images(split, data_dir=None, max_images_per_class=None):
    """List of the images of one split in exactly the order that make_dataset(shuffle=False) reads them.

    Order: classes alphabetically, within a class by file name. Used to match the predictions with file names.

    Args:
        max_images_per_class: if a number N, only take the first N images (by name) of each class. Used for quick
            test runs, not for real results.
    Returns:
        (paths, labels, class_names): list of paths (str), list of integer labels, list of class names.
    """
    files, _ = list_data(data_dir, tuple(dict.fromkeys(("train", split))))
    class_names = list(files["train"])
    paths, labels = [], []
    for i, name in enumerate(class_names):
        fs = files[split][name][:max_images_per_class] if max_images_per_class else files[split][name]
        paths += [str(f) for f in fs]
        labels += [i] * len(fs)
    return paths, labels, class_names


def make_dataset(split, data_dir=None, batch_size=32, image_size=DEFAULT_INPUT_SHAPE[:2],
                 input_range="0_1", label_mode="int", shuffle=None, seed=SEED, resize=False,
                 max_images_per_class=None):
    """Create a tf.data.Dataset for one split.

    Args:
        split: "train", "val" or "test".
        data_dir: root directory containing train/val/test.
        batch_size: batch size.
        image_size: (H, W) that images must have, default (512, 512).
        input_range: "0_1" (divide by 255, matches the default backbone input_range="0_1") or "0_255".
            MUST equal the input_range used when building the backbone, otherwise the images are divided
            by 255 twice or not at all.
        label_mode: "int" (integer labels, used with sparse_categorical_crossentropy) or "onehot"
            (needed for CategoricalCrossentropy with label smoothing).
        shuffle: None -> shuffle only in train; True/False to force it.
        seed: shuffling seed (reshuffled at every epoch).
        resize: False -> raise an error if an image has the wrong size; True -> bilinear resize to image_size.
        max_images_per_class: take only the first N images of each class (quick test run), default takes everything.
    Returns:
        (ds, class_names): ds yields (float32 images (N, H, W, 3), labels (N,) int32 or (N, number of classes));
        class_names is the list of class names, index = label.
    """
    if input_range not in INPUT_RANGES:
        raise ValueError(f"input_range must be one of {INPUT_RANGES}, got {input_range!r}")
    if label_mode not in ("int", "onehot"):
        raise ValueError(f"label_mode must be 'int' or 'onehot', got {label_mode!r}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    paths, labels, class_names = list_images(split, data_dir, max_images_per_class)
    num_classes = len(class_names)
    size = tuple(int(v) for v in image_size)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if (split == "train") if shuffle is None else shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def read(image_path, image_label):
        x = _decode(image_path, size, input_range, resize)
        y = tf.cast(image_label, tf.int32)
        return x, (tf.one_hot(y, num_classes) if label_mode == "onehot" else y)

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), class_names


# =====================================================================================
# Data quality checks
# =====================================================================================
def check_data(data_dir=None, num_samples=32, image_size=DEFAULT_INPUT_SHAPE[:2], resize=False,
               seed=SEED, splits=SPLITS):
    """Trial-decode a random sample of images in each split and print a report.

    Checks: images can be read, have the right size, the original number of channels, whether they are really grayscale
    or colour, and the value range. A corrupt image or a wrong size (when resize=False) is an ERROR; a truly colour image
    is only a WARNING (DeepGray uses grayscale images; a colour image keeps its 3 different channels).

    Args:
        num_samples: number of images trial-decoded in each split (set it larger than the total number of images to check them all).
    Returns:
        dict report per split.
    Raises:
        DataError: there are corrupt images or images of the wrong size.
    """
    files, _ = list_data(data_dir, splits)
    rng = random.Random(seed)
    h, w = (int(v) for v in image_size)
    report, errors = {}, []
    for split, classes in files.items():
        all_files = [f for fs in classes.values() for f in fs]
        sample = rng.sample(all_files, min(num_samples, len(all_files)))
        sizes, channels = Counter(), Counter()
        true_color, low, high, corrupt = 0, 255, 0, []
        for f in sample:
            try:
                a = tf.io.decode_image(tf.io.read_file(str(f)), channels=0,
                                       expand_animations=False).numpy()
            except Exception as e:   # corrupt file, wrong format, ...
                corrupt.append(f"{f.name} ({type(e).__name__})")
                continue
            sizes[(a.shape[0], a.shape[1])] += 1
            channels[a.shape[2]] += 1
            if a.shape[2] >= 3 and not ((a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all()):
                true_color += 1
            low, high = min(low, int(a.min())), max(high, int(a.max()))
        wrong_size = {k: v for k, v in sizes.items() if k != (h, w)}
        report[split] = {"checked": len(sample), "sizes": dict(sizes), "channels": dict(channels),
                         "true_color_images": true_color, "min": low, "max": high, "corrupt": corrupt}
        print(f"[{split}] trial-decoded {len(sample)}/{len(all_files)} images | sizes {dict(sizes)} | "
              f"original channels {dict(channels)} | pixel values [{low}, {high}]"
              + (f" | WARNING: {true_color} images are truly colour images" if true_color else ""))
        if corrupt:
            errors.append(f"{split}: {len(corrupt)} files could not be read: {corrupt[:5]}")
        if wrong_size and not resize:
            errors.append(f"{split}: some images are not {h}x{w}: {wrong_size} "
                          f"(pass resize=True to resize automatically)")
    if errors:
        raise DataError("The data has problems:\n  - " + "\n  - ".join(errors))
    return report


def check_duplicates(data_dir=None, splits=SPLITS):
    """Find files with COMPLETELY IDENTICAL CONTENT (same MD5) located in different splits.

    It only catches exact copies. It does NOT detect a flipped/rotated/scaled version of the same original image, so it
    is no substitute for splitting by source file before offline augmentation. It must read every file, so it can take
    time on a large dataset.

    Returns:
        list of duplicate groups, each group is a list of (split, path) located in 2 or more splits.
    """
    files, _ = list_data(data_dir, splits)
    by_hash = {}
    for split, classes in files.items():
        for fs in classes.values():
            for f in fs:
                digest = hashlib.md5(f.read_bytes()).hexdigest()
                by_hash.setdefault(digest, []).append((split, str(f)))
    duplicates = [v for v in by_hash.values() if len({s for s, _ in v}) > 1]
    if duplicates:
        print(f"WARNING: {len(duplicates)} groups of identical files lie in several splits (data leakage). Examples:")
        for group in duplicates[:3]:
            print("   - " + " | ".join(f"{s}: {Path(p).name}" for s, p in group))
    else:
        print("No completely identical files between the splits "
              "(a flipped/rotated copy of the same source image cannot be excluded).")
    return duplicates
