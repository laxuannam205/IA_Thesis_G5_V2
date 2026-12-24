# -*- coding: utf-8 -*-
"""Export the final dataset of Stage 1 to output_stage1 and check it.

output_stage1/
    train/<class>/<20 hex>.png     uint8 grayscale 512x512 images (originals and augmented images share the class folder, anonymized names: no '_augN')
    val/, test/                    EVAL_LAYOUT='flat' (default, "blind test"): FLAT folder, anonymized names <20 hex>.png,
                                   no label revealed; the true labels sit next to them in val_labels.csv, test_labels.csv
                                   'by_class': <subset>/<class>/<20 hex>.png
    dataset_manifest.csv           final table: one row per image (id, source_id, label, class_id, split, is_augmented, aug_index,
                                   png_path, file_name, ...); the id still carries '_augN' and is the key to trace an image back to its source file
    class_index.json               mapping label -> integer

Images are placed with hard links (no extra disk space) or copied if the file system does not support them.
Stage 2 reads both layouts (see effv2b0/data.py).
"""
import os
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
import PIL
import scipy
import sklearn

from .augmentation import augment_params
from .config import EVAL_SPLITS, PAPER_SPLIT_TOTALS, PAPER_TARGET_COUNTS, PAPER_TOTAL, SPLIT_NAMES
from .images import stage1_params
from .splitting import MODE_TEXT, ROLES, leakage_stats, paper_match_report, split_mode
from .utils import DGError, blind_file_name, label_dir, load_png, place_file, save_csv, save_json, tqdm


def get_class_index(df, classes):
    present = set(df["label"])
    return {c: i for i, c in enumerate(c for c in classes if c in present)}


def normalize_step(image):
    """Step 8 (check): (H, W) uint8 -> (H, W, 3) float32 in [0, 1]: only divide by 255 and replicate the gray channel (no colormap).
    Stage 2 does exactly this inside tf.data when loading each batch (effv2b0/data.py)."""
    normalized = image.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.repeat(normalized[:, :, np.newaxis], 3, axis=2))


def verify_normalized_tensor(tensor, size=None):
    """List of problems (empty = passed): dtype, shape, the [0, 1] range, three identical channels."""
    problems = []
    if tensor.dtype != np.float32:
        problems.append(f"dtype must be float32, got {tensor.dtype}")
    if tensor.ndim != 3 or tensor.shape[2] != 3 or (size and tensor.shape[:2] != (size, size)):
        return problems + [f"shape must be ({size or 'H'}, {size or 'W'}, 3), got {tensor.shape}"]
    if not np.isfinite(tensor).all():
        problems.append("contains NaN/infinity")
    if float(tensor.min()) < 0 or float(tensor.max()) > 1:
        problems.append(f"values outside [0, 1]: min={tensor.min()}, max={tensor.max()}")
    if not (np.array_equal(tensor[..., 0], tensor[..., 1]) and np.array_equal(tensor[..., 1], tensor[..., 2])):
        problems.append("the three channels are not identical")
    return problems


# ═══ Export the train / val / test folders ═══
def export_folders(ctx, df):
    """Distribute the images into ctx.out/train, val, test. Returns a table in the same row order as `df`: png_path points to the file in <subset>/ and
    a file_name column is added. On a re-run: the three folders and the two old *_labels.csv files are deleted and created again from scratch."""
    flat = ctx.cfg["EVAL_LAYOUT"] == "flat"
    bad_split = sorted(set(df["split"]) - set(SPLIT_NAMES))
    if bad_split:
        raise DGError("DG-PL-011", f"Invalid subset values {bad_split} (only {list(SPLIT_NAMES)} are accepted).")
    sources = [ctx.abs_path(p) for p in df["png_path"]]
    # check BEFORE deleting anything: all source images exist, none lies inside the three folders about to be recreated, anonymized names do not collide
    missing = [str(s) for s in sources if not s.exists()]
    if missing:
        raise DGError("DG-PL-011", f"{len(missing):,} source images are missing (example {missing[0]}).", "Re-run Steps 1-7 to recreate the images.")
    prefixes = tuple(os.path.normcase(str((ctx.out / n).resolve())) + os.sep for n in SPLIT_NAMES)
    inside = [str(s) for s in sources if os.path.normcase(str(s.resolve())).startswith(prefixes)]
    if inside:
        raise DGError("DG-PL-011", f"{len(inside):,} source images lie inside the train/val/test folders (example {inside[0]}).")
    splits = df["split"].tolist()
    # anonymized file names for EVERY subset: no '_augN' or source_id revealed; the original id remains in the id column of dataset_manifest.csv
    rels = [f"{r.split}/{blind_file_name(r.id, r.split, ctx.seed)}" if flat and r.split in EVAL_SPLITS
            else f"{r.split}/{label_dir(r.label)}/{blind_file_name(r.id, r.split, ctx.seed)}" for r in df.itertuples(index=False)]
    all_rels = pd.Series(rels, dtype=object)   # anonymized names must be unique within each subset
    dup = all_rels[all_rels.duplicated()].unique().tolist()
    if dup:
        raise DGError("DG-PL-012", f"Anonymized file names collide ({len(dup):,} names, example {dup[0]}); nothing was written or deleted.",
                      "The id column must be unique within each subset; if it already is, change SEED.")
    for name in SPLIT_NAMES:
        if (ctx.out / name).exists():
            shutil.rmtree(ctx.out / name)
    for name in EVAL_SPLITS:   # the answers of the previous run must not survive
        (ctx.out / f"{name}_labels.csv").unlink(missing_ok=True)
    order = list(range(len(df)))
    if flat:   # avoid leaking labels through "Date modified": val/test are placed in the order of the sorted anonymized names (random with respect to class)
        order = [i for i in order if splits[i] not in EVAL_SPLITS] + sorted(
            (i for i in order if splits[i] in EVAL_SPLITS), key=rels.__getitem__)
    for i in tqdm(order, desc="Distributing images into train/val/test", unit="image", disable=len(order) < 300):
        place_file(sources[i], ctx.out / rels[i])
    out = df.copy()
    out["png_path"] = rels
    out["file_name"] = [r.rsplit("/", 1)[1] for r in rels]
    return out


def write_eval_labels(ctx, df, class_index):
    """Write ctx.out/val_labels.csv and test_labels.csv (NEXT TO the val/ and test/ folders): columns file_name, label, class_id, sorted by file_name.
    Written atomically, then re-read and compared with the disk. Returns {subset: (path, number of rows)}."""
    written = {}
    for name in EVAL_SPLITS:
        part = df.loc[df["split"] == name, ["file_name", "label"]].sort_values("file_name").reset_index(drop=True)
        part["class_id"] = part["label"].map(class_index)
        path = ctx.out / f"{name}_labels.csv"
        tmp = path.with_name(path.name + ".tmp")
        try:
            save_csv(part, tmp, safe=True)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        back = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        folder = ctx.out / name
        on_disk = {p.name for p in folder.iterdir() if p.suffix == ".png"} if folder.is_dir() else set()
        problems = []
        if len(back) != len(part):
            problems.append(f"row count {len(back):,} ≠ number of images in the subset {len(part):,}")
        if back["file_name"].duplicated().any() or set(back["file_name"]) != on_disk:
            problems.append(f"set of file_name ({back['file_name'].nunique():,}) ≠ set of .png files on disk ({len(on_disk):,}) or there are duplicate rows")
        if not back["label"].map(class_index).eq(back["class_id"]).all():
            problems.append("class_id does not match class_index")
        if problems:
            raise DGError("DG-PL-013", f"{path.name} does not match the {name}/ folder: " + "; ".join(problems))
        written[name] = (path, len(back))
    return written


def export_dataset(ctx, split_df):
    """Export train/val/test + dataset_manifest.csv + class_index.json (+ val_labels.csv, test_labels.csv). Returns (final_df, class_index)."""
    final_df = split_df.copy()
    class_index = get_class_index(final_df, ctx.classes)
    final_df["class_id"] = final_df["label"].map(class_index).astype(int)
    meta = [c for c in final_df.columns if c not in ("id", "source_id", "label", "class_id", "split", "is_augmented", "aug_index", "png_path")]
    final_df = final_df[["id", "source_id", "label", "class_id", "split", "is_augmented", "aug_index", "png_path"] + meta]
    ctx.out.mkdir(parents=True, exist_ok=True)
    final_df = export_folders(ctx, final_df)
    if ctx.cfg["EVAL_LAYOUT"] == "flat":
        write_eval_labels(ctx, final_df, class_index)
    save_csv(final_df, ctx.out / "dataset_manifest.csv", safe=True)
    save_json(class_index, ctx.out / "class_index.json")
    return final_df, class_index


# ═══ Final checks ═══
def check_layout(ctx, df, class_index):
    """Folder layout and labels of val/test according to EVAL_LAYOUT -> [(name, passed, details)]. Only READS ctx.out."""
    flat = ctx.cfg["EVAL_LAYOUT"] == "flat"
    res = []

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    bad = []
    for sp, lab, iid, fn, p in zip(df["split"], df["label"], df["id"], df["file_name"], df["png_path"]):
        folder = sp if flat and sp in EVAL_SPLITS else f"{sp}/{label_dir(lab)}"
        if fn != blind_file_name(iid, sp, ctx.seed) or p != f"{folder}/{fn}":
            bad.append(p)
    add("images are in the correct subset folder", not bad, f"{len(bad)} wrong, e.g. {bad[:1]}")
    # file names (all three subsets) do not reveal the class name, 'aug' or the first 24 characters of source_id (class names made only of hex
    # characters are skipped: they could collide with a hash)
    tokens = sorted(t for t in {str(c).lower() for c in class_index} | {"aug"} if not re.fullmatch(r"[0-9a-f]+", t))
    leaks = []
    for fn, sid in zip(df["file_name"], df["source_id"]):
        low, sid = str(fn).lower(), str(sid).lower()
        stem = low[:-4]
        if any(t in stem for t in tokens) or sid[:24] in low or stem in sid:
            leaks.append(fn)
    add("file names (train/val/test) do not reveal the class name, 'aug' or the first 24 characters of source_id", not leaks,
        f"{len(leaks)} leaking names, e.g. {leaks[:2]}")
    if not flat:
        extra = [f"{n}_labels.csv" for n in EVAL_SPLITS if (ctx.out / f"{n}_labels.csv").exists()]
        add("by_class: no val_labels.csv / test_labels.csv", not extra, f"left over: {extra}")
        return res
    stray = []
    for n in EVAL_SPLITS:
        if (ctx.out / n).is_dir():
            stray += [f"{n}/{e.name}" for e in (ctx.out / n).iterdir() if not e.is_file() or e.suffix != ".png"]
    add("val/ and test/ contain no sub-folders and no files other than .png", not stray,
        f"{len(stray)} unexpected entries, e.g. {stray[:3]}")
    for n in EVAL_SPLITS:
        part = df[df["split"] == n]
        path = ctx.out / f"{n}_labels.csv"
        if not path.is_file():
            add(f"{n}_labels.csv sits next to the {n}/ folder", False, f"not found: {path}")
            continue
        lab = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        cols_ok = list(lab.columns) == ["file_name", "label", "class_id"]
        add(f"{n}_labels.csv has exactly the 3 columns file_name, label, class_id", cols_ok, f"columns: {list(lab.columns)}")
        if not cols_ok:
            continue
        on_disk = {p.name for p in (ctx.out / n).iterdir() if p.suffix == ".png"} if (ctx.out / n).is_dir() else set()
        in_csv, in_man = set(lab["file_name"]), set(part["file_name"])
        add(f"{n}: file names in {n}_labels.csv = .png files on disk = manifest, no duplicate rows",
            in_csv == on_disk == in_man and not lab["file_name"].duplicated().any(),
            f"CSV {len(lab):,} rows, disk {len(on_disk):,}, manifest {len(in_man):,}")
        joined = lab.merge(part[["file_name", "label"]].rename(columns={"label": "manifest_label"}), on="file_name", how="left")
        n_label = int((joined["label"] != joined["manifest_label"]).sum())
        n_cid = int((joined["class_id"] != joined["label"].map(lambda v: str(class_index.get(v)))).sum())
        add(f"{n}: labels in {n}_labels.csv match the manifest row by row and class_id = class_index[label]",
            n_label == 0 and n_cid == 0, f"{n_label} label mismatches, {n_cid} class_id mismatches")
    return res


def _checks_table(checks):
    """[(name, passed, details)] -> DataFrame (Check, Passed, Details)."""
    return pd.DataFrame([(n, ok, d) for n, ok, d in checks], columns=["Check", "Passed", "Details"])


def final_checks(ctx, final_df, class_index):
    """Conditions the dataset must satisfy before training. Returns a DataFrame (Check, Passed, Details); raises an error if any check fails."""
    mode, checks = split_mode(ctx.cfg), []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    check("ids are unique", final_df["id"].is_unique, f"{int(final_df['id'].duplicated().sum())} duplicated")
    missing = [p for p in final_df["png_path"] if not (ctx.out / p).exists()]
    check("every image exists on disk", not missing, f"{len(missing)} missing")
    on_disk = {n: sum(len(f) for _, _, f in os.walk(ctx.out / n)) for n in SPLIT_NAMES}
    in_man = {n: int(c) for n, c in final_df["split"].value_counts().reindex(list(SPLIT_NAMES), fill_value=0).items()}
    check("file counts in train/val/test match dataset_manifest.csv", on_disk == in_man,
          f"disk {on_disk} {'=' if on_disk == in_man else '≠'} manifest {in_man}")
    checks.extend(check_layout(ctx, final_df, class_index))
    lk, strict = leakage_stats(final_df), mode in ("A", "B") or ctx.cfg["GROUP_SPLIT_PAPER_ORDER"]
    if strict:
        check("no source_id appears in more than one subset", lk["sources_in_multiple_splits"] == 0,
              f"{lk['sources_in_multiple_splits']} source file(s) in more than one subset")
        check("augmented images are in the same subset as their source file",
              final_df[final_df["is_augmented"]].groupby("source_id")["split"].nunique().le(1).all())
    if mode == "A":
        check("validation/test contain original images only (mode A)", not final_df[final_df["split"] != "train"]["is_augmented"].any())
    check("every class is present in all 3 subsets",
          all(set(final_df[final_df["label"] == c]["split"]) == set(SPLIT_NAMES) for c in final_df["label"].unique()))
    size = ctx.cfg["TARGET_SIZE"]
    sample = final_df if len(final_df) <= 400 else final_df.sample(frac=1, random_state=ctx.seed).groupby(["label", "split"]).head(8)
    bad = []
    for p in tqdm(sample["png_path"], desc="Checking images/tensors", disable=len(sample) < 100):
        img = load_png(ctx.out / p)
        if img.shape != (size, size) or img.dtype != np.uint8 or verify_normalized_tensor(normalize_step(img), size):
            bad.append(p)
    check(f"uint8 {size}x{size} images and float32 [0,1] 3-channel tensors with identical channels (Normalize step; {len(sample)} images)",
          not bad, f"{len(bad)} errors")
    check("grayscale 'L' PNG (no colormap, no JPEG)", all(str(p).lower().endswith(".png") for p in final_df["png_path"]))
    table = _checks_table(checks)
    if not table["Passed"].all():
        raise DGError("DG-PL-010", "Some checks failed:\n" + table[~table["Passed"]].to_string(index=False))
    return table


# ═══ Report ═══
def build_report(ctx, final_df, plan_df, rejected_df, state, source_df, source_warnings=()):
    """report.json: mode, class x subset counts, leakage, parameters, plan, differences from the paper, warnings, library versions."""
    cfg, mode = ctx.cfg, split_mode(ctx.cfg)
    counts = final_df.pivot_table(index="label", columns="split", values="id", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=list(SPLIT_NAMES), fill_value=0)
    paper_ok = cfg["PLAN_PRESET"] == "paper" and set(ctx.classes) == set(PAPER_TARGET_COUNTS)
    issues = paper_match_report(final_df) if paper_ok else ["cannot compare: the preset is not 'paper' or the 8 classes of the paper are not all present"]
    absent = [c for c in ctx.classes if c not in set(final_df["label"])]
    n_big = int((source_df["status"] == "too_large").sum())
    profile, params = augment_params(cfg)
    p1 = stage1_params(cfg)
    ratios = ctx.ratios
    deviations = [d for d in (
        "Order of split/augmentation: original samples are split first (paper: augment, then split)" if mode in ("A", "B") else None,
        "Validation/test contain original images only (paper: augmented images included)" if mode == "A" else None,
        "Split by source_id group (paper: split after augmentation, not grouped)" if mode == "C" and cfg["GROUP_SPLIT_PAPER_ORDER"] else None,
        "Augmentation profile 'safe' (paper: Keras ImageDataGenerator with 6 transformation types)" if profile == "safe" else None,
        f"Resize: {p1['interpolation']} (assumed; the paper does not state the interpolation)" if cfg["RESIZE_MODE"] != "app" else None,
        f"Missing class(es) {', '.join(absent)} (paper: 8 classes)" if absent else None,
        f"{n_big} file(s) larger than {cfg['MAX_INPUT_MIB']} MiB dropped before class capping" if n_big else None,
        f"Split ratio {ratios} differs from 0.6/0.2/0.2" if ratios != (0.6, 0.2, 0.2) else None,
        f"PCA variance threshold {cfg['PCA_VARIANCE_THRESHOLD']} differs from 0.95" if cfg["PCA_VARIANCE_THRESHOLD"] != 0.95 else None,
        f"Image size {cfg['TARGET_SIZE']} differs from 512" if cfg["TARGET_SIZE"] != 512 else None) if d]
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": ctx.seed, "sources": cfg["SOURCES"],
        "mode": mode, "mode_text": MODE_TEXT[mode],
        "execution_order": {"step_6": ROLES[mode][0], "step_7": ROLES[mode][1]},
        "part1_params": p1, "plan": plan_df.to_dict("records"),
        "rejected_by_reason": rejected_df["reason"].value_counts().to_dict(),
        "split_folders": {n: {"path": n + "/", "images": int((final_df["split"] == n).sum()),
                              "layout": "<label>/<hex>.png" if n == "train" or cfg["EVAL_LAYOUT"] != "flat" else "flat: <hex>.png"}
                          for n in SPLIT_NAMES},
        "eval_layout": cfg["EVAL_LAYOUT"],
        "counts": {"images": int(len(final_df)), "originals": int((~final_df["is_augmented"]).sum()),
                   "augmented": int(final_df["is_augmented"].sum()), "by_class_and_split": counts.to_dict("index"),
                   "by_split": final_df["split"].value_counts().to_dict()},
        "leakage": leakage_stats(final_df),
        "augmentation": {"profile": profile, "source": cfg["AUGMENT_SOURCE"], "params": params},
        "paper_reference": {"split_totals": PAPER_SPLIT_TOTALS, "total": PAPER_TOTAL, "target_counts": PAPER_TARGET_COUNTS},
        "paper_match": {"exact": not issues, "comparable": paper_ok, "issues": list(issues)},
        "deviations_from_paper": deviations,
        "warnings": list(dict.fromkeys(list(state.get("warnings", [])) + list(source_warnings))),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pillow": PIL.__version__,
                     "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
    }
