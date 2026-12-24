"""Step ① · Input data: file list, labels (folder names), first-seen timestamps (BODMAS), dropping files listed in a CSV."""
import pathlib

import numpy as np
import pandas as pd


def sources_from_dir(root, classes=None):
    """[(folder, class label), ...]: every sub-folder of root is one class. classes = list of folder names to take (None = all)."""
    root = pathlib.Path(root)
    if classes is None:
        classes = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    return [(root / c, c) for c in classes]


def list_files(sources, max_per_class=None, seed=42):
    """Table: one row per file (filename, label, file_size, path). sources = [(folder, class label), ...].
    max_per_class: take at most this many random files per class (seeded), for quick trials; None = take all."""
    rng = np.random.default_rng(seed)
    rows = []
    for folder, label in sources:
        folder = pathlib.Path(folder)
        if not folder.is_dir():
            print(f"⚠ Skipped, folder not found: {folder}")
            continue
        files = [p for p in sorted(folder.iterdir()) if p.is_file()]
        files = [(p, p.stat().st_size) for p in files]
        files = [(p, s) for p, s in files if s > 0]
        if max_per_class is not None and len(files) > max_per_class:
            files = [files[i] for i in sorted(rng.choice(len(files), max_per_class, replace=False))]
        rows += [{"filename": p.name, "label": label, "file_size": s, "path": str(p)} for p, s in files]
    return pd.DataFrame(rows, columns=["filename", "label", "file_size", "path"])


def read_timestamps(csv_file):
    """bodmas_metadata.csv (columns sha, timestamp = when BODMAS first saw the sample, UTC) -> Series: sha -> timestamp."""
    if csv_file is None or not pathlib.Path(csv_file).exists():
        print(f"⚠ No timestamp table ({csv_file}): step ② picks representatives by SHA-256, step ⑤ splits at random")
        return pd.Series(dtype="datetime64[ns, UTC]")
    table = pd.read_csv(csv_file, usecols=["sha", "timestamp"])
    return pd.Series(pd.to_datetime(table.timestamp, utc=True, format="ISO8601").to_numpy(),
                     index=table.sha.str.lower().to_numpy())


def sort_by_time(table, timestamps):
    """Adds the column timestamp (file name without extension = SHA-256 of the BODMAS sample), then sorts each class from OLD to NEW
    (no timestamp, e.g. DikeDataset benign: placed last, by file name). Re-indexes 0, 1, 2, ..."""
    key = table.filename.map(lambda t: pathlib.Path(t).stem.lower())
    # EMPTY timestamp table (no timestamp file, e.g. RawMal-TF): pandas cannot map an empty datetime Series → assign NaT directly
    table = table.assign(timestamp=key.map(timestamps) if len(timestamps) else pd.NaT)
    table["timestamp"] = pd.to_datetime(table.timestamp, utc=True)
    class_order = {l: n for n, l in enumerate(table.label.unique())}
    return (table.assign(_label=table.label.map(class_order))
                 .sort_values(["_label", "timestamp", "filename"], na_position="last", kind="stable")
                 .drop(columns="_label").reset_index(drop=True))


def read_bytes(path):
    """Whole file -> uint8 array: one element per byte, values 0..255 (read only, the file is never executed)."""
    return np.fromfile(path, dtype=np.uint8)


PE_HEADER_BYTES = 64          # the DOS header: 'MZ' at offset 0, e_lfanew (offset of the PE signature) at 0x3C


def pe_check(path):
    """Reads only the header of a file (the file is never executed) and tells whether it is a Windows PE file: 'MZ' at offset 0 and the
    signature 'PE\\0\\0' at the offset e_lfanew stored at 0x3C. Returns (is_pe, reason, first_bytes): reason = "PE" or why the file is not one."""
    try:
        with open(path, "rb") as f:
            head = f.read(PE_HEADER_BYTES)
            first = head[:4].hex(" ").upper()
            if len(head) < PE_HEADER_BYTES:
                return False, "shorter than 64 bytes", first
            if head[:2] != b"MZ":
                return False, "no MZ header", first
            e_lfanew = int.from_bytes(head[0x3C:0x40], "little")
            if e_lfanew < 4 or e_lfanew > 64 * 2 ** 20:
                return False, "e_lfanew out of range", first
            f.seek(e_lfanew)
            if f.read(4) != b"PE\0\0":
                return False, "MZ header but no PE signature at e_lfanew", first
            return True, "PE", first
    except OSError as ex:
        return False, f"cannot be read ({type(ex).__name__})", ""


def keep_pe_files(table):
    """Step ① input filter (Table 3.4 of the report): keeps only Windows PE files (pe_check). Added 2026-12-02: until then the filter was described but
    not applied, and 120 benign files of DikeDataset that are Office documents (ZIP / OLE2) or DOS executables went through the pipeline.
    Row index unchanged (= id in image_list.csv). Returns (remaining table, DataFrame of the removed files: filename, label, file_size, reason, first_bytes, path)."""
    checks = [pe_check(p) for p in table.path]
    ok = np.array([c[0] for c in checks], bool)
    removed = table.loc[~ok, ["filename", "label", "file_size", "path"]].assign(
        reason=[c[1] for c, k in zip(checks, ok) if not k], first_bytes=[c[2] for c, k in zip(checks, ok) if not k])
    removed = removed[["filename", "label", "file_size", "reason", "first_bytes", "path"]]
    kept = table[ok]
    if len(removed):
        per_class = ", ".join(f"{l} {n:,}" for l, n in removed.label.value_counts().sort_index().items())
        per_reason = ", ".join(f"{r} {n:,}" for r, n in removed.reason.value_counts().items())
        print(f"① PE filter: {len(removed):,} of {len(table):,} files are not Windows PE files and are removed ({per_class}; {per_reason}); "
              f"{len(kept):,} PE files go on")
    else:
        print(f"① PE filter: all {len(table):,} files have an MZ header and a PE signature")
    return kept, removed


def summary(table):
    """Per class: number of files, smallest (KB), largest (MB), number with a timestamp, earliest, latest."""
    return table.groupby("label").agg(
        n_files=("filename", "size"), min_KB=("file_size", lambda s: round(s.min() / 1024, 1)),
        max_MB=("file_size", lambda s: round(s.max() / 2 ** 20, 1)), with_timestamp=("timestamp", "count"),
        earliest=("timestamp", lambda s: f"{s.min():%Y-%m-%d}" if s.notna().any() else "—"),
        latest=("timestamp", lambda s: f"{s.max():%Y-%m-%d}" if s.notna().any() else "—"),
    ).sort_values("n_files", ascending=False)


def hex_dump(b, n_bytes=64, per_line=16):
    """offset | 16 bytes in hex | printable characters."""
    lines = []
    for o in range(0, min(n_bytes, len(b)), per_line):
        chunk = b[o:o + per_line]
        lines.append(f"{o:08X}  {' '.join(f'{v:02X}' for v in chunk):<{per_line * 3}} "
                     + "".join(chr(v) if 32 <= v < 127 else "." for v in chunk))
    return "\n".join(lines)


def drop_files_by_list(table, csv_file, label="trojan"):
    """Drops from class `label` the files whose names are in the `filename` column of csv_file (BODMAS: bodmas/dropped_trojan_files.csv = 7,786 trojan
    files of 15 families also present in dropper, built from the family column of bodmas_metadata.csv). csv_file = None: drop nothing.
    Returns (remaining table, the CSV table read)."""
    if not csv_file:
        return table, None
    dropped = pd.read_csv(csv_file, encoding="utf-8-sig")
    kept = table[~((table.label == label) & table.filename.isin(dropped.filename))]          # row index unchanged (= id in image_list.csv)
    print(f"① Dropped from {label} {len(table) - len(kept):,} files listed in {pathlib.Path(csv_file).name} ({dropped.family.nunique()} families); "
          f"{label} keeps {int((kept.label == label).sum()):,} files, the other classes are unchanged")
    return kept, dropped


def keep_files_by_list(table, csv_file):
    """Keeps EXACTLY the files (label, filename) listed in csv_file (e.g. bodmas/kept_files_bodmas5.csv = the 5-class files that passed ② in the BODMAS 8-class run);
    every row of the CSV must exist in table (missing → error, so the dataset cannot silently differ). Row index unchanged (= id in image_list.csv). csv_file = None: unchanged.
    Returns (remaining table, the CSV table read)."""
    if not csv_file:
        return table, None
    lst = pd.read_csv(csv_file, encoding="utf-8-sig", usecols=["label", "filename"], dtype=str)
    keys = set(zip(lst.label, lst.filename))
    missing = sorted(keys - set(zip(table.label, table.filename)))
    if missing:
        raise ValueError(f"① keep list {pathlib.Path(csv_file).name}: {len(missing):,}/{len(keys):,} files are not in the input data (e.g. {missing[:3]})")
    kept = table[[k in keys for k in zip(table.label, table.filename)]]
    print(f"① Kept exactly {len(kept):,}/{len(table):,} files per {pathlib.Path(csv_file).name} ({lst.label.nunique()} classes: "
          + ", ".join(f"{l} {n:,}" for l, n in kept.label.value_counts().sort_index().items()) + ")")
    return kept, lst
