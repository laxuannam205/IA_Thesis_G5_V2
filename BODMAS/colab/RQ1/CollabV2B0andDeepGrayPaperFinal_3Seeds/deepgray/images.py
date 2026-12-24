# -*- coding: utf-8 -*-
"""Steps 1-4 of the paper, applied to each file: bytes -> 2D matrix -> grayscale image -> PCA compression -> resize to 512x512.

- Step 1: read the file intact as a uint8 vector (no decompression, no execution) + SHA-256 (which is the `source_id`).
- Step 2: H x W matrix, width W from the Nataraj table (larger file -> wider image), last row padded with zeros.
- Step 3: grayscale image in mode 'L' (no colormap) + per-pixel PNG round-trip check.
- Step 4: PCA fitted SEPARATELY on each image (so there is no train/val/test leakage through PCA), keeping enough components for 95 %
  of the variance and then reconstructing the image; afterwards resize to 512x512. PCA only compresses information, it does not change the size.

The [0, 1] normalization and the replication to 3 channels (Step 8) are NOT done here but when loading batch by batch (Stage 2):
about 19,000 images of 512x512x3 float32 would take roughly 60 GB of RAM if loaded at once.

This module is imported by joblib worker processes, so it only imports lightweight libraries.
"""
import hashlib
import io
import math
import shutil
import struct
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA

from .utils import DGError, fingerprint, read_csv, save_csv, save_json, save_png, tqdm

# ═══ Step 1 – Read bytes ═══
OLE_MAGIC = bytes([0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1])


def detect_format(data):
    """Recognize PE/OLE by the byte signature (not by the file extension)."""
    b = bytes(data[:4096]) if len(data) > 4096 else bytes(data)
    if b[:8] == OLE_MAGIC:
        return "OLE_STANDARD"
    if b[:2] != b"MZ":
        return "UNSUPPORTED"
    if len(data) < 0x40:
        return "PE_ABNORMAL"
    (e_lfanew,) = struct.unpack_from("<I", bytes(data[0x3C:0x40]))
    sig = bytes(data[e_lfanew:e_lfanew + 4]) if e_lfanew + 4 <= len(data) else b""
    return "PE_STANDARD" if sig == b"PE\x00\x00" else "PE_ABNORMAL"


def read_bytes_step(path, max_bytes=None):
    """Step 1: read the whole file into a 1D uint8 vector + SHA-256. Only READS bytes, never executes/decompresses."""
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise DGError("DG-IN-001", f"File not found: {p} ({exc})") from exc
    if size == 0:
        raise DGError("DG-IN-003", f"Empty file: {p}")
    if max_bytes is not None and size > max_bytes:
        raise DGError("DG-IN-004", f"File of {size / 2**20:.1f} MiB exceeds the {max_bytes / 2**20:.0f} MiB limit: {p}",
                      "Increase the MAX_INPUT_MIB setting if you really want to process this file.")
    try:
        data = np.fromfile(p, dtype=np.uint8)
    except OSError as exc:
        raise DGError("DG-IN-002", f"Cannot read the file: {p} ({exc})") from exc
    return {"data": data, "sha256": hashlib.sha256(data.data).hexdigest(), "size_bytes": size}


# ═══ Step 2 – 2D matrix ═══
_NATARAJ_TABLE = ((10, 32), (30, 64), (60, 128), (100, 256), (200, 384), (500, 512), (1000, 768))   # (KiB, W)
_NATARAJ_DEFAULT_WIDTH = 1024


def nataraj_width(size_bytes):
    size_kib = size_bytes / 1024.0
    for upper, width in _NATARAJ_TABLE:
        if size_kib < upper:
            return width
    return _NATARAJ_DEFAULT_WIDTH


def resolve_width(size_bytes, n_bytes, policy, fixed_width=256, custom_width=256):
    if policy == "nataraj_table":
        return nataraj_width(size_bytes)
    if policy == "fixed":
        return fixed_width
    if policy == "sqrt_n":
        return max(1, math.ceil(math.sqrt(n_bytes)))
    if policy == "custom":
        return custom_width
    raise ValueError(f"Invalid WIDTH_POLICY: {policy}")


def to_2d_step(data, width):
    """Step 2: 1D uint8 vector -> matrix (H, W); the last row is padded with zeros."""
    if width <= 0:
        raise ValueError("The width W must be a positive integer.")
    n = data.shape[0]
    height = math.ceil(n / width)
    padding = height * width - n
    if padding:
        padded = np.zeros(height * width, dtype=np.uint8)
        padded[:n] = data
    else:
        padded = data
    return {"matrix": padded.reshape(height, width), "width": width, "height": height, "padding_bytes": padding}


# ═══ Step 3 – Grayscale image ═══
ROUNDTRIP_MAX_PIXELS = 80_000_000   # below Pillow's "decompression bomb" warning threshold (89.5 million)


def to_gray_step(matrix, roundtrip=True):
    """Step 3: uint8 matrix -> grayscale image in mode 'L'; per-pixel PNG round-trip check (roundtrip=True)."""
    image = Image.fromarray(matrix)
    if image.mode != "L":
        raise DGError("DG-PL-001", f"The grayscale image created has mode '{image.mode}' instead of 'L'.")
    if not roundtrip:
        return image
    if matrix.size > ROUNDTRIP_MAX_PIXELS:   # too large to reopen safely with PIL: compare array <-> image directly
        if not np.array_equal(np.array(image), matrix):
            raise DGError("DG-PL-002", "Byte round-trip check failed (large image, direct check).")
        return image
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    reloaded = np.array(Image.open(io.BytesIO(buf.getvalue())))
    if reloaded.shape != matrix.shape or not np.array_equal(reloaded, matrix):
        bad = int(np.sum(reloaded != matrix)) if reloaded.shape == matrix.shape else -1
        raise DGError("DG-PL-002", f"Byte round-trip check failed ({bad} pixels differ).",
                      "This is a serious error in the grayscale-image step.")
    return image


# ═══ Step 4 – PCA compression and resize ═══
_SVD_SOLVERS = ("covariance_eigh", "full")   # 'covariance_eigh' is fast for tall-narrow matrices; fall back to 'full' if sklearn refuses


def _fit_pca(matrix_f, n_components):
    """Fit PCA trying each solver in turn. A constant image makes sklearn divide 0/0 (the warning is deliberately ignored: that case is caught separately).
    Do NOT fit PCA from several threads at once within one process; joblib/loky uses several PROCESSES, so it is safe."""
    last = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
        for solver in _SVD_SOLVERS:
            try:
                pca = PCA(n_components=n_components, svd_solver=solver)
                pca.fit(matrix_f)
                return pca
            except ValueError as exc:
                last = exc
    raise last


def pca_step(matrix, mode="A", variance_threshold=0.95):
    """Step 4a: PCA fitted SEPARATELY on each image (H rows = H samples, W columns = W features)."""
    def skipped(reason):
        return {"image": matrix.copy(), "skipped": True, "reason": reason, "k": None, "ratio": None}

    if mode == "A" and not 0.0 < variance_threshold < 1.0:
        raise DGError("DG-PL-005", f"The PCA variance threshold must lie in (0, 1), currently {variance_threshold}.")
    if matrix.shape[0] < 2:
        return skipped("The image has only 1 row (H<2): not enough samples to run PCA.")
    matrix_f = matrix.astype(np.float32)
    pca = _fit_pca(matrix_f, 1 if mode == "B" else variance_threshold)
    if np.isnan(pca.explained_variance_ratio_).any():
        return skipped("The image has zero variance (constant image): PCA skipped.")
    if mode == "B":
        proj = pca.transform(matrix_f)[:, 0]
        lo, hi = float(proj.min()), float(proj.max())
        norm = np.zeros_like(proj) if hi - lo < 1e-12 else (proj - lo) / (hi - lo) * 255.0
        image = np.clip(np.round(norm), 0, 255).astype(np.uint8).reshape(-1, 1)
        return {"image": image, "skipped": False, "reason": None, "k": 1, "ratio": float(pca.explained_variance_ratio_[0])}
    rec = pca.inverse_transform(pca.transform(matrix_f))
    return {"image": np.clip(np.round(rec), 0, 255).astype(np.uint8), "skipped": False, "reason": None,
            "k": int(pca.n_components_), "ratio": float(np.sum(pca.explained_variance_ratio_))}


def resize_step(image, size, mode="app"):
    """Step 4b: to (size, size). 'app' = bilinear stretch; 'paper_assumed' = zero-pad to a square then bicubic."""
    if mode == "paper_assumed":
        h, w = image.shape
        side = max(h, w)
        canvas = np.zeros((side, side), dtype=np.uint8)
        canvas[:h, :w] = image
        image, resample = canvas, Image.Resampling.BICUBIC
    else:
        resample = Image.Resampling.BILINEAR
    return np.array(Image.fromarray(image).resize((size, size), resample=resample), dtype=np.uint8)


def run_compress_and_resize(gray_matrix, params):
    """Step 4 = PCA then resize. When PCA is skipped, the ORIGINAL grayscale image is resized."""
    if gray_matrix.ndim != 2 or gray_matrix.dtype != np.uint8:
        raise ValueError(f"Step 4 needs a 2-dimensional uint8 grayscale image, got {gray_matrix.dtype} {gray_matrix.shape}.")
    pca = pca_step(gray_matrix, params["pca_mode"], params["pca_variance_threshold"])
    pre = gray_matrix if pca["skipped"] else pca["image"]
    final = resize_step(pre, params["target_size"], params["resize_mode"])
    return {"pca_mode": params["pca_mode"], "pca_k": pca["k"], "pca_var_ratio": pca["ratio"], "pca_skipped": pca["skipped"],
            "pca_skip_reason": pca["reason"], "final_image": final, "constant": bool(final.min() == final.max())}


def stage1_params(cfg):
    """Stage 1 parameters gathered in one place: they go into the cache fingerprint and into the worker processes."""
    return {"width_policy": cfg["WIDTH_POLICY"], "fixed_width": cfg["FIXED_WIDTH"], "custom_width": cfg["CUSTOM_WIDTH"],
            "pca_mode": cfg["PCA_MODE"], "pca_variance_threshold": cfg["PCA_VARIANCE_THRESHOLD"],
            "target_size": cfg["TARGET_SIZE"], "resize_mode": cfg["RESIZE_MODE"], "roundtrip_check": cfg["ROUNDTRIP_CHECK"],
            "interpolation": "bilinear" if cfg["RESIZE_MODE"] == "app" else "bicubic+zero_padding(assumed)"}


def process_file(task, params, png_level):
    """Worker process for Steps 1-4 of ONE file -> dict. Depends only on its arguments (safe for joblib/loky)."""
    try:
        if not task["path"]:
            raise DGError("DG-IN-002", f"Could not extract the file from the zip: {task.get('error', '')}")
        read = read_bytes_step(task["path"], task["max_bytes"])
        width = resolve_width(read["size_bytes"], read["data"].shape[0], params["width_policy"],
                              params["fixed_width"], params["custom_width"])
        to2d = to_2d_step(read["data"], width)
        to_gray_step(to2d["matrix"], params["roundtrip_check"])
        comp = run_compress_and_resize(to2d["matrix"], params)
        sha = read["sha256"]
        png_name = f"{sha[:24]}.png"
        save_png(comp["final_image"], Path(task["out_dir"]) / png_name, png_level)
        return {"status": "ok", "source_id": sha, "size_bytes": read["size_bytes"], "detected_format": detect_format(read["data"]),
                "width": to2d["width"], "height": to2d["height"], "padding_bytes": to2d["padding_bytes"],
                "pca_mode": comp["pca_mode"], "pca_k": comp["pca_k"], "pca_var_ratio": comp["pca_var_ratio"],
                "pca_skipped": comp["pca_skipped"], "pca_skip_reason": comp["pca_skip_reason"],
                "constant": comp["constant"], "png_name": png_name, "error": ""}
    except DGError as exc:
        return {"status": "too_large" if exc.code == "DG-IN-004" else "unreadable_file", "error": str(exc)}
    except MemoryError:
        return {"status": "out_of_memory", "error": f"Out of memory while processing {task['path']}"}
    except Exception as exc:   # one corrupt file must not break the whole run; the error appears in the status table
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


# ═══ Batch run (Steps 1-4 for every file in convert_df) ═══
META_COLS_P1 = ["label", "label_source", "match_method", "source_name", "selection_key", "cache_key"]
IMAGES_COLS = ["source_id", "label", "label_source", "match_method", "source_name", "selection_key", "cache_key", "status",
               "error", "size_bytes", "detected_format", "width", "height", "padding_bytes", "pca_mode", "pca_k",
               "pca_var_ratio", "pca_skipped", "pca_skip_reason", "constant", "png_path", "part1_fp"]


def _existing_path(r):
    """Existing file path of a row (a file in a directory), or None if the file is inside a zip and must be extracted."""
    p = r.get("path")
    return p if isinstance(p, str) and p else None


class ZipExtractor:
    """Put files of a zip into a temporary directory BATCH BY BATCH (files in a directory use their existing path), then delete them after processing.
    This way the disk never has to hold the whole extracted dataset. Temporary file names are sequence numbers, never taken from names inside the zip."""

    def __init__(self, sources, tmp_dir):
        self.sources, self.tmp = sources, Path(tmp_dir)
        self.zips = {}
        self.tmp.mkdir(parents=True, exist_ok=True)

    def _zip(self, i):
        if i not in self.zips:
            self.zips[i] = zipfile.ZipFile(self.sources[i]["zip"])
        return self.zips[i]

    def prepare(self, rows):
        """rows: the rows to process -> list of (path, error) in the same order. Reads the zip in position order so access is almost sequential."""
        results = [(_existing_path(r), "") for r in rows]
        needed = sorted((k for k, r in enumerate(rows) if _existing_path(r) is None), key=lambda k: (rows[k]["source_index"], rows[k]["offset"]))
        for k in needed:
            r, dest = rows[k], self.tmp / f"{k}.bin"
            try:
                with self._zip(r["source_index"]).open(r["zip_member"]) as src, open(dest, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                results[k] = (str(dest), "")
            except (OSError, zipfile.BadZipFile, RuntimeError, EOFError) as exc:   # bad CRC, corrupt zip, full disk...
                dest.unlink(missing_ok=True)
                results[k] = (None, f"{type(exc).__name__}: {exc}")
        return results

    def cleanup(self, results, rows):
        for (p, _), r in zip(results, rows):
            if p and _existing_path(r) is None:
                Path(p).unlink(missing_ok=True)

    def close(self):
        for z in self.zips.values():
            z.close()
        self.zips.clear()


def convert_images(ctx, convert_df, chunk=128):
    """Run Steps 1-4 for every file in convert_df. Returns images_df (one row per file, with its status).

    - Cache: a file whose `cache_key` (path + size + CRC/mtime) and Stage 1 parameter fingerprint match the previous run, and whose PNG is still
      on disk, is reused without re-reading the file. FORCE_RECOMPUTE=True ignores the cache. The table is written after every batch, so an
      interrupted run (or a Colab session whose disk was not wiped) can continue.
    - Parallel: WORKERS processes (joblib/loky); the result does not depend on the number of processes because every file is independent and uses no random numbers.
    - A failing file does not stop the run: it becomes a row with a status other than 'ok' in the table."""
    import joblib
    cfg, params = ctx.cfg, stage1_params(ctx.cfg)
    fp, level, workers = fingerprint(params), ctx.cfg["PNG_COMPRESS_LEVEL"], cfg["WORKERS"]
    out_dir, manifest = ctx.work / "images", ctx.work / "images_manifest.csv"
    prev = {}
    if manifest.exists() and not cfg["FORCE_RECOMPUTE"]:
        old = read_csv(manifest)
        old = old[(old["part1_fp"] == fp) & (old["status"] == "ok")]
        prev = {r["cache_key"]: r for r in old.to_dict("records") if ctx.abs_path(r["png_path"]).exists()}

    rows = convert_df.to_dict("records")
    results, todo = {}, []
    for i, r in enumerate(rows):
        hit = prev.get(r["cache_key"])
        if hit is not None:
            results[i] = {**hit, **{c: r.get(c) for c in META_COLS_P1}}   # labels come from the current scan
        else:
            todo.append(i)
    print(f"Cache: {len(results):,} images reused, {len(todo):,} files to convert (workers = {workers}).")

    def snapshot():
        df = pd.DataFrame([results[i] for i in sorted(results)])
        for c in IMAGES_COLS:
            if c not in df:
                df[c] = None
        for c in ("size_bytes", "width", "height", "padding_bytes", "pca_k", "pca_var_ratio"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df[IMAGES_COLS]

    t0 = time.time()
    extractor = ZipExtractor(cfg["SOURCES"], ctx.work / "tmp_in")
    bar = tqdm(total=len(todo), desc="Steps 1-4: file -> image", unit="file")
    par = joblib.Parallel(n_jobs=workers, backend="loky") if workers > 1 and len(todo) > 1 else None
    try:
        if par is not None:
            par.__enter__()   # keep the worker processes alive between batches
        for start in range(0, len(todo), chunk):
            idx = todo[start:start + chunk]
            part = [rows[i] for i in idx]
            prepared = extractor.prepare(part)
            tasks = [{"path": p, "error": err, "max_bytes": cfg["MAX_INPUT_MIB"] * 2 ** 20, "out_dir": str(out_dir)} for p, err in prepared]
            out = [process_file(t, params, level) for t in tasks] if par is None else par(
                joblib.delayed(process_file)(t, params, level) for t in tasks)
            extractor.cleanup(prepared, part)
            for i, res in zip(idx, out):
                meta = {c: rows[i].get(c) for c in META_COLS_P1}
                if res["status"] == "ok":
                    row = {**res, "png_path": ctx.rel_to_work(out_dir / res["png_name"])}
                else:
                    row = {**res, "source_id": None, "png_path": ""}
                results[i] = {**meta, **row, "part1_fp": fp}
            bar.update(len(idx))
            save_csv(snapshot(), manifest)   # written after every batch: an interrupted run can still continue
    finally:
        if par is not None:
            par.__exit__(None, None, None)
        extractor.close()
        bar.close()
    images = snapshot()
    save_csv(images, manifest)
    save_json({"fp": fp, "params": params}, ctx.work / "part1_params.json")
    print(f"✔ Done in {time.time() - t0:.1f} s ({len(todo) / max(time.time() - t0, 1e-9):.1f} files/s for the newly converted part).")
    return images


def validate_images(ctx, df):
    """Every 'ok' image: still exists, mode L, correct size. A bad image -> status 'invalid_image' (returns a copy of df)."""
    df, size = df.copy(), ctx.cfg["TARGET_SIZE"]
    for idx, row in tqdm(list(df[df["status"] == "ok"].iterrows()), desc="Validating images", disable=len(df) < 300):
        problem = ""
        try:
            with Image.open(ctx.abs_path(row["png_path"])) as im:
                if im.mode != "L":
                    problem = f"mode {im.mode} (expected L)"
                elif im.size != (size, size):
                    problem = f"size {im.size} (expected {size}x{size})"
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            problem = f"cannot open: {exc}"
        if problem:
            df.loc[idx, ["status", "error"]] = ["invalid_image", problem]
    return df
