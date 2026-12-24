# -*- coding: utf-8 -*-
"""Step 0: scan the sources (zip files or directories), assign labels, class plan (cap / target), seeded sampling.

A source = one zip or one directory + EXACTLY ONE labelling rule: 'directory' (the first sub-folder name = class label) or
'fixed' (one label for all files). A file without a label is "unlabeled": it is counted, NOT processed, and never
automatically labelled 'benign'.

Optimization compared with extracting everything: a zip is read through its table of contents (name, size, CRC), so there is no
need to extract 57 thousand files; only the files selected after the cap are extracted, in small batches (see images.convert_images).
No SHA-256 is computed per file here: SHA-256 is computed in Step 1 on exactly the selected files.
"""
import os
import zipfile
from pathlib import Path

import pandas as pd

from .config import BODMAS_EXCLUDED, PAPER_PRE_COUNTS, PAPER_TARGET_COUNTS, required_min_samples
from .utils import DGError, derive_seed

_JUNK_FILES = {".ds_store", "thumbs.db", "desktop.ini"}   # operating-system files, not samples


def _is_junk_file(name):
    return name.casefold() in _JUNK_FILES or name.startswith("._")


def normalize_label(raw):
    return str(raw).strip().lower()


def select_class(raw_label, valid):
    """-> (normalized label | None, rejection reason | None)."""
    if raw_label is None or pd.isna(raw_label):
        return None, "no_label"
    norm = normalize_label(raw_label)
    if not norm:
        return None, "no_label"
    if norm in valid:
        return norm, None
    if norm in PAPER_TARGET_COUNTS:   # one of the 8 classes of the paper but not selected
        return norm, "class_not_selected"
    if norm in BODMAS_EXCLUDED:
        return norm, "excluded_category"
    return norm, "unknown_label"


# ═══ Scanning ═══
def _find_class_root(path_parts, known_class_names):
    """The prefix (wrapping folder) directly below which the class folders are. None if no class name is found."""
    counts = {}
    for parts in path_parts:
        for k in range(len(parts) - 1):   # parts[k] is a folder (the last element is the file name)
            if parts[k].casefold() in known_class_names:
                counts.setdefault(tuple(parts[:k]), set()).add(parts[k].casefold())
    return max(counts, key=lambda p: (len(counts[p]), -len(p))) if counts else None


def scan_zip(path, known_class_names, find_root=True):
    """Read the zip's table of contents -> list of rows {rel_path, size_bytes, ident (CRC32), zip_member, offset, path=''}.

    find_root=True: automatically detect the wrapping folder; rel_path is counted from the folder that contains the class folders
    (a zip with or without a wrapping folder both work). Names inside a zip are never used as paths to write on disk."""
    p = Path(path)
    if not p.is_file():
        raise DGError("DG-IN-005", f"Zip file not found: {p}", "Check the zip path on Drive (DoAn/BODMAS_8_category_57207_file.zip).")
    with zipfile.ZipFile(p) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
    parts = [tuple(x for x in i.filename.replace("\\", "/").split("/") if x) for i in infos]
    root = _find_class_root(parts, known_class_names) if find_root else ()
    if root is None:
        top = sorted({q[0] for q in parts if q})[:10]
        raise DGError("DG-IN-005", f"No class folder found in {p.name}. Top-level entries: {top}",
                      "The zip needs sub-folders per class (trojan, worm, ..., benign), with or without a wrapping folder.")
    n = len(root)
    return [{"rel_path": "/".join(q[n:]), "size_bytes": i.file_size, "ident": i.CRC, "zip_member": i.filename,
             "offset": i.header_offset, "path": ""}
            for i, q in zip(infos, parts) if q[:n] == root and len(q) > n and not _is_junk_file(q[-1])]


def scan_directory(root):
    """Recursively scan a directory -> list of rows {rel_path, size_bytes, ident (mtime_ns), path}. Sorted by rel_path."""
    root = Path(root)
    if not root.is_dir():
        raise DGError("DG-IN-005", f"Source directory not found: {root}", "Check the path in the SOURCES configuration.")
    rows, stack = [], [root]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    stack.append(cur / e.name)
                elif e.is_file(follow_symlinks=False) and not _is_junk_file(e.name):
                    st = e.stat(follow_symlinks=False)
                    path = cur / e.name
                    rows.append({"rel_path": path.relative_to(root).as_posix(), "size_bytes": st.st_size,
                                 "ident": st.st_mtime_ns, "zip_member": "", "offset": 0, "path": str(path)})
    rows.sort(key=lambda r: r["rel_path"].casefold())   # order independent of how the operating system lists entries
    return rows


def scan_sources(cfg):
    """Scan every source in cfg['SOURCES'] and assign labels + status. Returns (source_df, warnings).

    status: ok | no_label | excluded_category (the 7 BODMAS categories the paper dropped) | class_not_selected | unknown_label |
    unreadable_file (empty file) | too_large (larger than MAX_INPUT_MIB, dropped RIGHT at scanning, before class capping)."""
    known = {c.casefold() for c in cfg["CLASSES"]} | set(PAPER_TARGET_COUNTS) | set(BODMAS_EXCLUDED)
    directory_roots = [Path(s["root"]).resolve() for s in cfg["SOURCES"] if "root" in s and s.get("rule", "directory") == "directory"]
    rows_all, warns = [], []
    for i, s in enumerate(cfg["SOURCES"]):
        rule = s.get("rule", "directory")
        if "zip" in s:
            rows, name = scan_zip(s["zip"], known, find_root=(rule == "directory")), Path(s["zip"]).stem
        else:
            root = Path(s["root"]).resolve()
            if rule == "fixed" and any(g == root or g in root.parents for g in directory_roots):
                warns.append(f"Source {i} ({root}) ignored: it lies inside another 'directory' source, so its files would be counted twice.")
                continue
            rows, name = scan_directory(root), s.get("name") or root.name
        for r in rows:
            parts = r["rel_path"].split("/")
            label, method = None, "unmatched"
            if rule == "fixed":
                label, method = normalize_label(s["fixed_label"]), "fixed"
            elif len(parts) > 1:
                label, method = normalize_label(parts[0]), "directory"
            r.update(source_index=i, label_source=name, label=label, match_method=method, source_name=parts[-1],
                     selection_key=f"{i}/{r['rel_path'].casefold()}", source_id="",
                     cache_key=f"{i}|{r['rel_path']}|{r['size_bytes']}|{r['ident']}")
        rows_all += rows
    if not rows_all:
        raise DGError("DG-IN-005", "No file found in the sources.", "Check the SOURCES configuration.")
    df = pd.DataFrame(rows_all)
    size_limit = cfg["MAX_INPUT_MIB"] * 2 ** 20
    status = []
    for label, size in zip(df["label"], df["size_bytes"]):
        if size == 0:
            status.append("unreadable_file")
            continue
        _, reason = select_class(label, cfg["CLASSES"])
        status.append("too_large" if reason is None and size > size_limit else (reason or "ok"))   # dropped before class capping
    df["status"] = status
    return df, warns


# ═══ Class plan: cap / target ═══
def class_setting(cfg, label):
    """(cap, target) of a class: PLAN_OVERRIDES > preset."""
    if label in cfg["PLAN_OVERRIDES"]:
        o = cfg["PLAN_OVERRIDES"][label]
        return o.get("cap"), o.get("target")
    if cfg["PLAN_PRESET"] == "paper" and label in PAPER_TARGET_COUNTS:
        target = PAPER_TARGET_COUNTS[label]
        # [Paper] number of original samples per class = min(before balancing, after balancing): large classes are reduced to the
        # target (trojan, worm), small classes use everything, and benign is exactly 1,083 samples even if the source has more.
        return min(PAPER_PRE_COUNTS[label], target), target
    return None, None


def build_plan(cfg, available):
    """Per-class plan table computed from counts only. Returns (plan_df, problems, warnings).

    available: number of valid original files | cap: maximum original files used (None = all) | used = min(available, cap) |
    target: desired number of images after augmentation | extra = max(0, target - used) | final = used + extra."""
    ratios = (cfg["TRAIN_RATIO"], cfg["VAL_RATIO"], cfg["TEST_RATIO"])
    rows, problems, warns = [], [], []
    for label in cfg["CLASSES"]:
        cap, target = class_setting(cfg, label)
        if cap is not None and cap < 1:
            problems.append(f"Class {label}: cap must be a positive integer or None.")
        if target is not None and target < 1:
            problems.append(f"Class {label}: target must be a positive integer or None.")
        n = int(available.get(label, 0))
        used = n if cap is None or cap < 1 else min(n, cap)
        target_set = target is not None and target >= 1
        tgt = target if target_set else used
        extra = max(0, tgt - used) if used else 0   # a class without original files: nothing to augment, final = 0
        rows.append({"label": label, "available": n, "cap": cap, "used": used, "dropped": n - used, "target": tgt,
                     "target_set": target_set, "extra": extra, "final": used + extra,
                     "ratio": round((used + extra) / used, 2) if used else 0.0})
    plan = pd.DataFrame(rows)
    plan["cap"] = plan["cap"].astype("Int64")   # None -> <NA> (no floating-point NaN shown)
    active = plan[plan["used"] > 0]
    if len(active) < 2:
        problems.append(f"Only {len(active)} class(es) have files ({', '.join(active['label'])}) - at least 2 classes are needed "
                        "for classification. Check the sources/labels.")
    empty = plan[plan["used"] == 0]["label"].tolist()
    if empty and len(active) >= 2:
        warns.append(f"Selected classes with no files (skipped): {', '.join(empty)}")
    need = required_min_samples(ratios)
    for r in active.itertuples():
        if r.used < need:
            problems.append(f"Class {r.label} uses only {r.used} original samples, at least {need} are needed to split into train/val/test {ratios}.")
        if r.extra > 0 and r.ratio > cfg["PLAN_RATIO_WARN"]:
            warns.append(f"Class {r.label} is augmented x{r.ratio:.2f} ({r.used} -> {r.final}): most images are variants of few "
                         "original samples (risk of overfitting).")
        if r.target_set and r.used > r.target:
            warns.append(f"Class {r.label} uses {r.used} original samples, more than its target {r.target}: all of them are kept.")
    return plan, problems, warns


def cap_priority(seed, label, key):
    """Priority number of a file when the class has more files than the cap: depends only on (seed, class, the file's own key)."""
    return derive_seed(seed, key, f"cap_sampling:{label}")


def draw_under_cap(items, cap, seed, label, key):
    """The `cap` elements of a class that are kept, in the exact order of `items`. Raising the cap only ADDS files, lowering it only REMOVES files."""
    if len(items) <= cap:
        return list(items)
    ranked = sorted(range(len(items)), key=lambda i: (cap_priority(seed, label, str(key(items[i])[0])), key(items[i])))
    return [items[i] for i in sorted(ranked[:cap])]


def apply_caps(df, plan, seed, label_col="label"):
    """Keep at most `cap` original samples per class (seeded draw by selection_key; not the first N files).
    Returns (kept df, df of files dropped by over_cap)."""
    keep_idx = []
    for r in plan[plan["used"] > 0].itertuples():
        records = list(df[df[label_col] == r.label].itertuples())
        chosen = records if (r.cap is None or pd.isna(r.cap)) else draw_under_cap(
            records, int(r.cap), seed, r.label,
            key=lambda t: (str(t.selection_key), str(t.source_id), str(t.label_source), str(t.source_name)))
        keep_idx.extend(t.Index for t in chosen)
    kept = df.loc[sorted(keep_idx)]
    dropped = df.drop(index=kept.index)
    dropped = dropped[dropped[label_col].isin(plan[plan["used"] > 0]["label"])]
    return kept, dropped


def plan_and_select(ctx, source_df):
    """Class plan from the number of 'ok' files, then the choice of the files that will be converted into images (seeded draw under the cap).
    Returns (plan0_df, convert_df, warnings)."""
    ok = source_df[source_df["status"] == "ok"]
    plan0, problems, warns = build_plan(ctx.cfg, ok["label"].value_counts().to_dict())
    if problems:
        raise DGError("DG-PL-007", "Invalid class plan:\n   - " + "\n   - ".join(problems),
                      "Fix the data sources or the PLAN_OVERRIDES / CLASSES configuration.")
    convert, _ = apply_caps(ok, plan0, ctx.seed)
    return plan0, convert.reset_index(drop=True), warns
