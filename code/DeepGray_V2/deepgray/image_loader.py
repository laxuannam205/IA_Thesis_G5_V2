"""Grayscale PNGs fed to the CNN (⑦ → ⑨), shared by every CNN: lists the tree <results_dir>/images/<split>/<family>/*.png, builds the image table,
creates a tf.data.Dataset (float32 images in [0, 1], 3 identical channels or the first `channels` channels; one-hot labels), copies the images to the Colab disk (from images.zip of the results folder, or from a loose images/ tree).

- Class order = alphabetical order of the folder names in train/ (fixed, identical for every split); val / test must have the same class set as train.
- Images must have the declared size (512 × 512): otherwise an error naming the file is raised, no silent resize.
- READ only: no online augmentation (train was augmented in ⑥), no class weight, no training.
"""
import pathlib
import shutil
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import tensorflow as tf

SPLIT_ORDER = ("train", "val", "test")
EXTENSIONS = (".png", ".jpg", ".jpeg")                     # case-insensitive
_EXPECTED_LAYOUT = "Expected layout: <results_dir>/images/<train|val|test>/<class name>/*.png"


class DataError(ValueError):
    """Wrong layout, missing class, broken image or wrong image size."""


def images_dir(results_dir):
    return str(pathlib.Path(results_dir) / "images")


# =====================================================================================
# Listing
# =====================================================================================
def list_files(images_root, splits=SPLIT_ORDER):
    """Scans the images/ folder and checks its layout.

    Returns:
        (files, skipped):
          files: {split: {class name: [Path, ...]}} (sorted by class name and file name).
          skipped: Counter of the files / folders ignored (odd extensions such as .ini, .db, sub-folders).
    Raises:
        DataError: missing folder, split without classes, splits with different class sets, or a class without any image in a split.
    """
    root = pathlib.Path(images_root)
    if not root.is_dir():
        raise DataError(f"Image folder not found: {root}\n{_EXPECTED_LAYOUT}")
    files, skipped = {}, Counter()
    for split in splits:
        d_split = root / split
        if not d_split.is_dir():
            raise DataError(f"Missing folder '{split}' in {root}\n{_EXPECTED_LAYOUT}")
        class_dirs = sorted(p for p in d_split.iterdir() if p.is_dir() and not p.name.startswith("."))
        if not class_dirs:
            raise DataError(f"'{d_split}' has no class folder yet (one sub-folder per class is needed).\n{_EXPECTED_LAYOUT}")
        files[split] = {}
        for d in class_dirs:
            items = []
            for f in sorted(d.iterdir()):
                if f.is_dir():
                    skipped["<sub-folder>"] += 1   # no recursive scan
                elif f.suffix.lower() in EXTENSIONS:
                    items.append(f)
                else:
                    skipped[f.suffix.lower() or f.name] += 1
            files[split][d.name] = items

    class_names = list(files[splits[0]])
    for split in splits[1:]:
        other = list(files[split])
        if other != class_names:
            raise DataError(
                f"Class set of '{split}' differs from '{splits[0]}': missing {sorted(set(class_names) - set(other))}, "
                f"extra {sorted(set(other) - set(class_names))}.")
    for split, per_class in files.items():
        empty = [name for name, fs in per_class.items() if not fs]
        if empty:
            raise DataError(f"Split '{split}' has classes without any image: {empty}")
    return files, skipped


def list_images(images_root, split):
    """Images of one split in the exact order make_dataset(shuffle=False) reads them: classes alphabetically, files by name inside a class.
    Returns (paths, labels, class_names): list of paths (str), list of integer labels, list of class names (taken from train/)."""
    files, _ = list_files(images_root, tuple(dict.fromkeys(("train", split))))
    class_names = list(files["train"])
    paths, labels = [], []
    for i, name in enumerate(class_names):
        fs = files[split][name]
        paths += [str(f) for f in fs]
        labels += [i] * len(fs)
    return paths, labels, class_names


def table_from_dir(results_dir):
    """Image table (filename, label, split, image_path) read from the tree <results_dir>/images/<split>/<label>/*.png — to run ⑦ → ⑨ straight from
    the saved images, without the previous steps in memory. When image_list.csv (from the image build) exists, augmentation, aug_params, source_image,
    timestamp, path are added and the id index is kept; the image_path column is RELATIVE to results_dir."""
    root = pathlib.Path(results_dir)
    files, skipped = list_files(images_dir(root), splits=SPLIT_ORDER)
    if skipped:
        print("⚠ Skipped in images/ (not images):", dict(skipped))
    table = pd.DataFrame([{"filename": f.stem, "label": label, "split": split, "image_path": f.relative_to(root).as_posix()}
                          for split, per_class in files.items() for label, fs in per_class.items() for f in fs])
    csv = root / "image_list.csv"
    if csv.exists():
        lst = pd.read_csv(csv, encoding="utf-8-sig")
        if "image_path" in lst and table.image_path.isin(lst.image_path).all():
            lst = lst.set_index("image_path")
            for c in ("augmentation", "aug_params", "source_image", "timestamp", "file_size", "path"):
                if c in lst:
                    table[c] = table.image_path.map(lst[c])
            if "id" in lst:
                table.index = table.image_path.map(lst["id"]).astype(int)
    for c in ("augmentation", "aug_params"):
        if c in table:
            table[c] = table[c].fillna("")
    return table


def images_per_class(results_dir, split="train"):
    """Series: class -> number of images of split `split` (class order as on disk)."""
    files, _ = list_files(images_dir(results_dir), splits=tuple(dict.fromkeys(("train", split))))
    return pd.Series({label: len(fs) for label, fs in files[split].items()})


# =====================================================================================
# Decoding and tf.data.Dataset
# =====================================================================================
def decode(path, size, channels=3):
    """Reads one PNG as float32 (H, W, channels) in [0, 1]. A grayscale image is decoded into 3 identical channels; channels = 1 takes the first one.
    A wrong-sized image raises an error that names the file."""
    h, w = size
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    ok = tf.reduce_all(tf.equal(tf.shape(img)[:2], [h, w]))
    check = tf.Assert(ok, ["Wrong image size, expected", h, "x", w, "- file:", path,
                           "- actual size:", tf.shape(img)[:2]], summarize=8)
    with tf.control_dependencies([check]):
        img = tf.identity(img)
    img = tf.cast(img, tf.float32)
    img = img / 255.0
    img.set_shape([h, w, 3])
    if channels != 3:
        img = img[..., :channels]
        img.set_shape([h, w, channels])
    return img


def make_dataset(results_dir, split, batch=16, image_size=512, seed=42, shuffle=None, channels=3):
    """tf.data.Dataset of one split: yields (float32 images (N, H, W, channels) in [0, 1], one-hot labels (N, n_classes)).
    shuffle: None -> shuffle only train (reshuffled every epoch, seeded); True / False to force. Returns (ds, class names)."""
    paths, labels, class_names = list_images(images_dir(results_dir), split)
    n_classes = len(class_names)
    size = (int(image_size), int(image_size))

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if (split == "train") if shuffle is None else shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def read(image_path, image_label):
        x = decode(image_path, size, channels)
        y = tf.cast(image_label, tf.int32)
        return x, tf.one_hot(y, n_classes)

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE), class_names


# =====================================================================================
# Colab: copy the images to the local disk
# =====================================================================================
IMAGES_ZIP = "images.zip"          # the images/ tree of a run as ONE stored zip in the results folder (written by save_results.save_images_zip)


def _unzip_images(zip_file, dest):
    """Unpacks the members images/<split>/<family>/<file> of the zip into dest. Member names are data: only members of exactly that shape with an image
    extension are written, and no part may be empty, '.', '..' or hold a backslash or a colon. Returns the number of images written."""
    n = 0
    with zipfile.ZipFile(zip_file) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if info.is_dir() or len(parts) != 4 or parts[0] != "images" or parts[1] not in SPLIT_ORDER \
                    or any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts) or pathlib.PurePosixPath(parts[3]).suffix.lower() not in EXTENSIONS:
                continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
            n += 1
    return n


def copy_results_local(source, dest="/content/cnn_images", only=("images", "image_list.csv"), n_threads=8):
    """Brings images/ (and image_list.csv) of the results folder to a folder of the local disk, because the CNN re-reads thousands of PNGs at EVERY epoch
    and reading through Drive is very slow. Returns the destination folder (layout images/<split>/<label>/*.png).
    - <source>/images.zip (a run of 2026-12-05 or later on Colab): the zip is copied in one read and unpacked; done once per zip (a marker file records
      its size and time). dest may be the results folder itself (local machine, results downloaded with the zip): the zip is then unpacked in place.
    - a loose <source>/images/ tree (older runs, local machine): copied file by file with n_threads threads (one small file read from Drive costs about
      0.6 s); files already present with the same size are skipped."""
    source, dest = pathlib.Path(source), pathlib.Path(dest)
    same = source.resolve() == dest.resolve()
    t0, zip_file = time.time(), source / IMAGES_ZIP
    if "images" in only and zip_file.is_file():
        stat = zip_file.stat()
        stamp, marker = f"{stat.st_size}:{int(stat.st_mtime)}", dest / ".images_zip_unpacked"
        if (dest / "images").is_dir() and (same or (marker.is_file() and marker.read_text(encoding="utf-8") == stamp)):
            print(f"Images of {zip_file} already unpacked in {dest / 'images'}")
        else:
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / "images").is_dir():                 # an older local copy (never the results folder: `same` was handled above)
                shutil.rmtree(dest / "images")
            tmp = dest / "_images_zip.tmp"
            try:
                if not same:
                    shutil.copyfile(zip_file, tmp)
                n = _unzip_images(zip_file if same else tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
            if not same:
                marker.write_text(stamp, encoding="utf-8")
            print(f"Unpacked {n:,} images ({stat.st_size / 2**20:.0f} MB) from {zip_file} to {dest / 'images'} · {time.time() - t0:.0f} s")
        only = tuple(name for name in only if name != "images")
    if same:
        return str(dest)
    todo = []
    for name in only:
        p = source / name
        if not p.exists():
            continue
        for f in ([p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]):
            target = dest / f.relative_to(source)
            if not (target.exists() and target.stat().st_size == f.stat().st_size):
                todo.append((f, target))

    def copy(pair):
        f, target = pair
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
        return target.stat().st_size

    n_files, n_bytes = 0, 0
    with ThreadPoolExecutor(max(1, n_threads)) as ex:
        for size in ex.map(copy, todo):
            n_files, n_bytes = n_files + 1, n_bytes + size
            if n_files % 1000 == 0:
                print(f"  copied {n_files:,} files · {time.time() - t0:.0f} s", flush=True)
    print(f"Copied {n_files:,} new files ({n_bytes / 2**20:.0f} MB) from {source} to {dest} · {time.time() - t0:.0f} s")
    return str(dest)


def read_image(results_dir, image_path):
    """uint8 array of one saved image: the loose file <results_dir>/<image_path> when it exists, else the member <image_path> of <results_dir>/images.zip."""
    import io
    import numpy as np
    from PIL import Image
    root = pathlib.Path(results_dir)
    if (root / image_path).is_file():
        with Image.open(root / image_path) as im:
            return np.array(im)
    with zipfile.ZipFile(root / IMAGES_ZIP) as z:
        return np.array(Image.open(io.BytesIO(z.read(str(image_path)))))
