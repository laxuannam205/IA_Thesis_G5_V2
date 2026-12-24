# -*- coding: utf-8 -*-
"""Utilities shared by both stages (only numpy, pandas, Pillow and tqdm are required)."""
import hashlib
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm   # text version (no widget): the progress bar always prints its final 100% line and works on Colab


class DGError(Exception):
    """Error with a code (DG-*) and a hint on how to fix it."""

    def __init__(self, code, message, hint=""):
        super().__init__(f"[{code}] {message}" + (f"\n   → {hint}" if hint else ""))
        self.code = code


# ═══ Seed: deterministic in (seed, sample key, purpose), independent of ordering or the number of processes ═══
def derive_seed(global_seed, sample_key, purpose):
    payload = f"{global_seed}:{sample_key}:{purpose}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def make_rng(global_seed, sample_key, purpose):
    return np.random.default_rng(derive_seed(global_seed, sample_key, purpose))


def fingerprint(*objs):
    """Short fingerprint of a group of parameters/data (to know whether a cache is still valid)."""
    return hashlib.sha256(json.dumps(objs, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:12]


# ═══ Reading / writing ═══
def csv_safe(df):
    """File names and labels are untrusted data: string cells starting with = + - @ get a leading ' (prevents Excel formula injection)."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype).startswith("str"):
            out[col] = out[col].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v)
    return out


def save_csv(df, path, safe=False):
    """UTF-8 CSV with a BOM (so that Excel detects the encoding)."""
    (csv_safe(df) if safe else df).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""])


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_png(arr, path, level=1):
    """Write a lossless uint8 grayscale PNG atomically (write a process-specific .tmp file, then rename it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).save(tmp, format="PNG", compress_level=level)
    os.replace(tmp, path)


def load_png(path):
    """Load a uint8 grayscale image (H, W). Rejects images that are not in mode L."""
    with Image.open(path) as im:
        if im.mode != "L":
            raise DGError("DG-IM-001", f"The image is not in grayscale mode 'L' ({im.mode}): {path}")
        return np.array(im, dtype=np.uint8)


def make_item_id(source_id, aug_index):
    short = source_id[:24]
    return short if aug_index == 0 else f"{short}_aug{aug_index}"


def blind_file_name(item_id, split, seed):
    """Anonymized file name of EVERY subset (train/val/test): '<20 hex>.png'. Deterministic in (seed, subset, id): the subset name
    is part of the hash input so two subsets never share a name; it contains no label, source_id or '_aug'. The original file /
    augmented copy can be traced through dataset_manifest.csv (id, source_id, split, aug_index, file_name)."""
    h = hashlib.sha256(f"{seed}:blind:{split}:{item_id}".encode()).hexdigest()[:20]
    return f"{h}.png"


def label_dir(label):
    """Class folder name (unusual characters -> '_')."""
    return re.sub(r"[^\w.-]+", "_", str(label))


# ═══ Files and directories ═══
def place_file(src, dst):
    """Place `src` at `dst` without using extra disk space: a hard link if possible, otherwise a copy."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}   # images: compared by size + modification time (re-reading thousands of images from Drive is too slow)


def scan_tree(root, exclude=()):
    """{relative path (with /): (size in bytes, mtime_ns)} of every file under `root`. A single pass that does not enter first-level
    entries listed in `exclude`. A missing directory -> {}."""
    result, stack = {}, [(Path(root), "")]
    while stack:
        folder, prefix = stack.pop()
        try:
            with os.scandir(folder) as it:
                for e in it:
                    if not prefix and e.name in exclude:
                        continue
                    if e.is_dir(follow_symlinks=False):
                        stack.append((Path(e.path), f"{prefix}{e.name}/"))
                    elif e.is_file():
                        st = e.stat()
                        result[f"{prefix}{e.name}"] = (st.st_size, st.st_mtime_ns)
        except FileNotFoundError:
            continue
    return result


def _same_content(a, b, chunk=1 << 20):
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(chunk), fb.read(chunk)
            if x != y:
                return False
            if not x:
                return True


def _is_up_to_date(s, d, info_s, info_d, compare_content=True):
    """Is the copy at `d` already the latest version of `s`? The same size is NOT enough to conclude (model weights, CSV and JSON of
    two runs often have the same size but different content): non-image files are compared byte by byte; images by modification
    time (the copy must be newer than the source).
    compare_content=False: the same size is enough (used when we only want to know whether Drive has all files, not to pick the newer one)."""
    if info_s[0] != info_d[0]:
        return False
    if not compare_content:
        return True
    if Path(s).suffix.lower() in _IMAGE_SUFFIXES:
        return info_d[1] >= info_s[1] - 2_000_000_000
    return _same_content(s, d)


def _copy_with_retry(s, d, attempts):
    """Copy one file, check its size after copying, retry when Drive reports an error (overload, dropped connection). Returns the last error or None."""
    error = None
    for attempt in range(max(1, attempts)):
        try:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
            if d.stat().st_size != s.stat().st_size:
                raise OSError(f"file size after copying differs from the source: {d}")
            return None
        except OSError as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(min(30, 2 ** attempt))
    return error


def compare_trees(source, dest, exclude=()):
    """(missing, size mismatch, extra): relative paths that `source` has but `dest` lacks / has with a different size / only `dest` has."""
    a, b = scan_tree(source, exclude), scan_tree(dest, exclude)
    return ([r for r in a if r not in b], [r for r in a if r in b and a[r][0] != b[r][0]], [r for r in b if r not in a])


def sync_directory(source, dest, workers=6, mirror=True, description="Sync", attempts=5, exclude=(), verify=True, compare_content=True):
    """Copy the directory tree `source` -> `dest` (for example local disk -> Drive) with a few threads, retries and a final verification.

    ⚠ On a Drive mounted in Colab, "copy finished" only means Drive has RECEIVED the file into its local cache; the real upload to
    Drive runs in the background, and the final verification of this function re-reads that same cache, so it does NOT prove that
    the Drive web has every file (the `val/` folder may not be there yet, or may be dropped when Drive reports an error). To be
    sure, use `sync_to_drive` (flush the queue, remount, verify against the real copy).

    - A file at `dest` that is already the latest version of the source is skipped (see `_is_up_to_date`), so re-running after an
      interruption resumes where it stopped.
    - Every copied file is size-checked; Drive I/O errors are retried `attempts` times (waiting 1, 2, 4... seconds).
      A file that still fails raises DG-IO-004 (after all other files were attempted; nothing is deleted at `dest`).
    - mirror=True: files at `dest` that `source` lacks are DELETED (so that `dest` is identical to `source`; avoids mixing in results of old runs).
    - exclude: names of first-level entries (folders or files) ignored on both sides: neither copied nor deleted.
    - verify=True: finally walk `dest` again and compare the file list + sizes with `source`; a mismatch raises an error.
    The default number of threads is low (6): Drive on Colab often reports "An error occurred with Google Drive" when written by dozens of threads at once.
    Returns (files copied, files skipped, files deleted, total bytes copied).
    """
    source, dest = Path(source).resolve(), Path(dest)
    if not source.is_dir():
        raise DGError("DG-IO-001", f"Source directory to sync not found: {source}")
    if mirror and (len(dest.resolve().parts) < 3 or dest.resolve() == source):
        raise DGError("DG-IO-002", f"Refusing to mirror into {dest} (too close to the drive root, or identical to the source).")
    exclude = set(exclude)
    src_files, dst_files = scan_tree(source, exclude), scan_tree(dest, exclude)
    to_update, skipped = [], 0
    for rel, info in src_files.items():
        if rel in dst_files and _is_up_to_date(source / rel, dest / rel, info, dst_files[rel], compare_content):
            skipped += 1
        else:
            to_update.append(rel)
    dest.mkdir(parents=True, exist_ok=True)
    needed_bytes = sum(src_files[r][0] for r in to_update)
    try:   # A full Drive is a frequent cause of Drive errors: warn early (do not stop, because Drive's free-space figures are not exact)
        free = shutil.disk_usage(dest).free
        if 0 < free < needed_bytes * 1.02:
            print(f"⚠ {dest}: {free / 2**30:.2f} GiB free but about {needed_bytes / 2**30:.2f} GiB must be copied. "
                  "Free up Drive space (including the Trash) if copying reports errors.")
    except OSError:
        pass

    def copy(rel):
        return rel, _copy_with_retry(source / rel, dest / rel, attempts)

    errors, total_bytes = {}, 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rel, e in tqdm(pool.map(copy, to_update), total=len(to_update), desc=description, unit="file", disable=len(to_update) < 300):
            if e is None:
                total_bytes += src_files[rel][0]
            else:
                errors[rel] = e
    if errors:
        example = next(iter(errors.items()))
        raise DGError("DG-IO-004", f"{len(errors):,}/{len(to_update):,} files could not be copied to {dest} after {attempts} attempts "
                                   f"(example {example[0]}: {type(example[1]).__name__}: {example[1]}).",
                      "Re-run exactly this cell: files already copied are skipped, so only the missing part is copied. If it still "
                      "fails: check the Drive free space, or re-run cell 0.1 (remount Drive).")
    deleted = 0
    if mirror and dest.exists():
        for rel in dst_files:
            if rel not in src_files:
                (dest / rel).unlink(missing_ok=True)
                deleted += 1
        for root_dir, _subdirs, _files in os.walk(dest, topdown=False):
            rel_root = Path(root_dir).relative_to(dest).parts
            if rel_root and rel_root[0] not in exclude and not any(Path(root_dir).iterdir()):
                Path(root_dir).rmdir()
    if hasattr(os, "sync"):
        os.sync()   # flush the write buffers (Drive on Colab writes asynchronously)
    if verify:
        missing, mismatched, extra = compare_trees(source, dest, exclude)
        if missing or mismatched or (mirror and extra):
            raise DGError("DG-IO-004", f"Verification after syncing does not match at {dest}: {len(missing):,} missing, "
                                       f"{len(mismatched):,} with a different size"
                                       + (f", {len(extra):,} extra" if mirror else "") + f" (example {(missing + mismatched + extra)[:2]}).",
                          "Re-run this cell to finish the sync.")
    return len(to_update), skipped, deleted, total_bytes


def flush_to_drive(mount_point="/content/drive"):
    """Force Google Drive (mounted in Colab) to upload its ENTIRE write queue to the real Drive, then remount it. After this call
    everything listed under `mount_point` is the REAL copy on Drive, no longer a local cache. May take several minutes (depending on
    the number of files not yet uploaded).

    Why it is needed: Drive on Colab writes asynchronously. `shutil.copy` returns immediately and `os.stat` sees a file of the full
    size, but the Drive web still lacks it (or never gets it, if Drive reports "An error occurred with Google Drive" or the runtime is
    disconnected before the upload finishes).
    Outside Colab: does nothing and returns False. Returns True once everything was flushed and remounted."""
    try:
        from google.colab import drive
    except ImportError:
        return False
    print("Waiting for Drive to upload its ENTIRE write queue to the real Drive (may take several minutes)...", flush=True)
    try:
        drive.flush_and_unmount()
    except Exception as exc:   # noqa: BLE001: google.colab raises many kinds of errors; report briefly, with a way to fix it
        raise DGError("DG-IO-005", f"Drive could not flush its write queue: {type(exc).__name__}: {exc}",
                      "Check the Drive free space (a full Drive is a frequent cause, the Trash included), re-run cell 0.1 with "
                      "REMOUNT_DRIVE = True, then re-run this cell (files already on Drive are skipped).") from exc
    drive.mount(mount_point)
    if not Path(mount_point).is_dir() or not any(Path(mount_point).iterdir()):
        drive.mount(mount_point, force_remount=True)
    return True


def sync_to_drive(pairs, workers=6, description="Sync to Drive", repair_rounds=2, mount_point="/content/drive"):
    """`sync_directory` for Drive, plus the step that CANNOT be skipped: flush the queue, remount, verify against the REAL copy, copy
    again whatever Drive dropped, and repeat until the real Drive is complete (at most `repair_rounds` repair rounds; if files are
    still missing it raises DG-IO-004).

    pairs: list of (source, dest) or (source, dest, exclude); the pairs are copied first, pushed to Drive ONCE, then verified.
    Returns a dict: copied, skipped, deleted, bytes (first copy round), repaired (number of files that had to be copied again
    after Drive finished uploading), confirmed (True = verified on the real Drive; False = not running on Colab, so there is no
    queue to wait for)."""
    pairs = [(c[0], c[1], tuple(c[2]) if len(c) > 2 else ()) for c in pairs]

    def run(round_no):
        totals = []
        for source, dest, exclude in pairs:
            name = description if len(pairs) == 1 else f"{description}: {Path(dest).name}"
            if round_no:   # repair round: we only need to know whether the real Drive has every file at the right size
                name += f" (repair, round {round_no})"
            totals.append(sync_directory(source, dest, workers=workers, exclude=exclude, description=name, compare_content=not round_no))
        return [sum(t[i] for t in totals) for i in range(4)]

    copied, skipped, deleted, n_bytes = run(0)
    result = {"copied": copied, "skipped": skipped, "deleted": deleted, "bytes": n_bytes, "repaired": 0, "confirmed": False}
    if not flush_to_drive(mount_point):
        return result
    for round_no in range(1, repair_rounds + 2):
        still_missing = run(round_no)[0]   # after Drive finished uploading and was remounted: missing / wrong-size files are copied again
        if still_missing == 0:
            result["confirmed"] = True
            return result
        result["repaired"] += still_missing
        if round_no > repair_rounds:
            break
        print(f"⚠ The real Drive was still missing or had a wrong size for {still_missing:,} files after uploading: copied again, "
              "waiting for Drive to upload them.", flush=True)
        flush_to_drive(mount_point)
    raise DGError("DG-IO-004", f"After {repair_rounds} repair rounds the real Drive is still missing or has a wrong size for {still_missing:,} files.",
                  "Usually caused by a full Drive (clean Drive and the Trash) or a faulty Drive connection: re-run cell 0.1 with "
                  "REMOUNT_DRIVE = True, then re-run this cell.")


def write_file_list(folder, name="file_list.csv", skip=("COMPLETE.json",)):
    """Write `folder/<name>` listing EVERY file in the folder (relative path, size in bytes, SHA-256) so that completeness and
    integrity can be checked after a backup. Skips the list itself and the names in `skip`. Returns (number of files, total bytes)."""
    folder = Path(folder)
    rows = []
    for rel, (size, _mtime) in sorted(scan_tree(folder).items()):
        if rel == name or rel in skip:
            continue
        h = hashlib.sha256()
        with open(folder / rel, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        rows.append({"path": rel, "size_bytes": size, "sha256": h.hexdigest()})
    pd.DataFrame(rows, columns=["path", "size_bytes", "sha256"]).to_csv(folder / name, index=False, encoding="utf-8-sig")
    return len(rows), sum(r["size_bytes"] for r in rows)


def check_dataset_complete(folder):
    """Is the `output_stage1` dataset in `folder` COMPLETE? Compares dataset_manifest.csv with the files on disk: every image in the
    manifest exists (not empty), the number of files in train/val/test equals the number of manifest rows, flat val/test have a labels file.
    Returns (passed, details). An interrupted copy leaves an incomplete train/ folder behind: this function catches that case."""
    folder = Path(folder)
    manifest = folder / "dataset_manifest.csv"
    if not folder.is_dir() or not manifest.is_file():
        return False, f"{manifest} not found"
    df = pd.read_csv(manifest, encoding="utf-8-sig", keep_default_na=False, usecols=["png_path", "split"])
    tree = scan_tree(folder)
    missing = [p for p in df["png_path"] if tree.get(p, (0, 0))[0] == 0]
    if missing:
        return False, f"missing or empty {len(missing):,}/{len(df):,} images listed in the manifest (example {missing[0]})"
    on_disk = {n: sum(1 for r in tree if r.startswith(f"{n}/")) for n in ("train", "val", "test")}
    in_manifest = {n: int((df["split"] == n).sum()) for n in on_disk}
    if on_disk != in_manifest:
        return False, f"file counts on disk {on_disk} differ from the manifest {in_manifest}"
    for n in ("val", "test"):
        flat = not any(r.count("/") > 1 for r in tree if r.startswith(f"{n}/"))
        if flat and f"{n}_labels.csv" not in tree:
            return False, f"{n}_labels.csv is missing"
    return True, f"{len(df):,} images match the manifest ({in_manifest})"


def clean_directory(folder, allowed):
    """Delete EVERYTHING inside `folder` (keeping the folder itself). Only runs when `folder` is inside one of the directories in
    `allowed` (or is one of them); otherwise it refuses. Returns the number of files deleted."""
    target = Path(folder).resolve()
    if not any(target == Path(g).resolve() or Path(g).resolve() in target.parents for g in allowed):
        raise DGError("DG-IO-003", f"Refusing to delete outside the allowed area: {target}")
    target.mkdir(parents=True, exist_ok=True)
    n_files = sum(len(files) for _, _, files in os.walk(target))
    for entry in target.iterdir():
        shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
    return n_files


def write_parameters(rows, folder, name, title):
    """Write the annotated parameter table as <name>.csv and <name>.md.

    rows: list of (group, parameter, value, description). Returns the DataFrame.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cols = ["Group", "Parameter", "Value", "Description"]
    df = pd.DataFrame([{cols[0]: g, cols[1]: k, cols[2]: json.dumps(v, ensure_ascii=False, default=str)
                        if isinstance(v, (dict, list, tuple)) else ("None" if v is None else v), cols[3]: d} for g, k, v, d in rows])
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    lines = [f"# {title}\n"]
    for group, part in df.groupby(cols[0], sort=False):
        lines += [f"\n## {group}\n", f"| {cols[1]} | {cols[2]} | {cols[3]} |", "|---|---|---|"]
        lines += [f"| `{r[cols[1]]}` | `{r[cols[2]]}` | {r[cols[3]]} |" for _, r in part.iterrows()]
    (folder / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def markdown_table(df, digits=4):
    """DataFrame -> Markdown table (no tabulate library needed). The index becomes the first column."""
    d = df.reset_index()
    header = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
