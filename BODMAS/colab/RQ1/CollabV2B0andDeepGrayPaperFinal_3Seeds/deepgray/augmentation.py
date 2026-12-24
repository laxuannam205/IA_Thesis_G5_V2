# -*- coding: utf-8 -*-
"""Image augmentation engine: reproduces Keras ImageDataGenerator.random_transform exactly, using scipy.ndimage.

Profile 'app' [Paper: transformation types; magnitudes: Proposed]: rotation, horizontal/vertical shift, shear, zoom, horizontal flip.
Profile 'safe' [New, DIFFERENT from the paper]: integer pixel shift + brightness/contrast change + Gaussian noise.

⚠ A pixel position corresponds to a BYTE POSITION in the file: a horizontal flip reverses the byte order within a row; rotation/shear/zoom
interpolate byte values that do not exist; a shift cuts off bytes at the edge. Profile 'safe' avoids those operations.

Each copy uses its own seed derived from (SEED, source_id, copy index), so the result does not depend on the run order or the number of
processes. A lightweight module (numpy, scipy, Pillow) because it is imported by joblib worker processes.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

from .utils import load_png, make_rng, save_png, tqdm


def _sample_shift(rng, shift_range, size):
    """Keras way of drawing a shift: int -> random signed integer number of pixels; float -> uniform; < 1 is a fraction of the image size."""
    if isinstance(shift_range, int) and not isinstance(shift_range, bool):
        shift = float(rng.integers(0, shift_range)) * float(rng.choice([-1, 1]))
    else:
        shift = float(rng.uniform(-shift_range, shift_range))
    if shift_range < 1:
        shift *= size
    return shift


def sample_transform_params(rng, p, shape):
    height, width = shape
    theta = 0.0
    if p["rotation"] and p["rotation_range"]:
        theta = float(rng.uniform(-p["rotation_range"], p["rotation_range"]))
    tx = 0.0
    if p["height_shift"] and p["height_shift_range"]:
        tx = _sample_shift(rng, p["height_shift_range"], height)
    ty = 0.0
    if p["width_shift"] and p["width_shift_range"]:
        ty = _sample_shift(rng, p["width_shift_range"], width)
    shear = 0.0
    if p["shear"] and p["shear_range"]:
        shear = float(rng.uniform(-p["shear_range"], p["shear_range"]))
    zx = zy = 1.0
    if p["zoom"] and p["zoom_range"]:
        zx, zy = (float(v) for v in rng.uniform(1.0 - p["zoom_range"], 1.0 + p["zoom_range"], 2))
    flip = bool(p["horizontal_flip"] and rng.random() < 0.5)
    return {"theta": theta, "tx": tx, "ty": ty, "shear": shear, "zx": zx, "zy": zy, "flip": flip}


def affine_matrix_and_offset(tp, shape):
    """(2x2 matrix, offset) for scipy.ndimage.affine_transform in (row, column) order; composes R·T·S·Z around the centre like Keras.
    None when the transformation is the identity."""
    height, width = shape
    parts = []
    if tp["theta"] != 0:
        t = np.deg2rad(tp["theta"])
        parts.append(np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]))
    if tp["tx"] != 0 or tp["ty"] != 0:
        parts.append(np.array([[1, 0, tp["tx"]], [0, 1, tp["ty"]], [0, 0, 1]], dtype=float))
    if tp["shear"] != 0:
        s = np.deg2rad(tp["shear"])
        parts.append(np.array([[1, -np.sin(s), 0], [0, np.cos(s), 0], [0, 0, 1]]))
    if tp["zx"] != 1 or tp["zy"] != 1:
        parts.append(np.array([[tp["zx"], 0, 0], [0, tp["zy"], 0], [0, 0, 1]], dtype=float))
    if not parts:
        return None
    matrix = parts[0]
    for part in parts[1:]:
        matrix = np.dot(matrix, part)
    o0, o1 = float(height) / 2 - 0.5, float(width) / 2 - 0.5
    matrix = np.dot(np.dot(np.array([[1, 0, o0], [0, 1, o1], [0, 0, 1]]), matrix),
                    np.array([[1, 0, -o0], [0, 1, -o1], [0, 0, 1]]))
    matrix = matrix[[1, 0, 2]][:, [1, 0, 2]]   # swap the x/y axes like Keras (M' = P·M·P)
    return matrix[:2, :2], matrix[:2, 2]


def apply_transform(image, tp, fill_mode):
    """One transformation of a 2D float image: affine (order-1 interpolation) then horizontal flip."""
    result = image
    affine = affine_matrix_and_offset(tp, image.shape)
    if affine is not None:
        matrix, offset = affine
        result = ndimage.affine_transform(image, matrix, offset, order=1, mode=fill_mode, cval=0.0)
    if tp["flip"]:
        result = result[:, ::-1]
    return result


def transform_app(image, rng, p):
    tp = sample_transform_params(rng, p, image.shape)
    return np.clip(np.round(apply_transform(image.astype(np.float32), tp, p["fill_mode"])), 0, 255).astype(np.uint8)


def transform_safe(image, rng, p):
    """Profile 'safe': shift by WHOLE pixels (no interpolation, empty area = 0) + mild brightness/contrast change + Gaussian noise."""
    h, w = image.shape
    m = int(p["max_shift_px"])
    dy, dx = (int(v) for v in rng.integers(-m, m + 1, size=2))
    out = np.zeros_like(image)
    sy0, sy1, dy0 = max(0, -dy), min(h, h - dy), max(0, dy)
    sx0, sx1, dx0 = max(0, -dx), min(w, w - dx), max(0, dx)
    out[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = image[sy0:sy1, sx0:sx1]
    c = rng.uniform(1 - p["contrast"], 1 + p["contrast"])
    b = rng.uniform(-p["brightness"], p["brightness"])
    arr = out.astype(np.float32) * c + b + rng.normal(0.0, p["noise_sigma"], out.shape)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def augment_image(image, rng, profile, params):
    return transform_safe(image, rng, params) if profile == "safe" else transform_app(image, rng, params)


def augment_params(cfg):
    """(profile, parameters of that profile)."""
    profile = cfg["AUGMENT_PROFILE"]
    return profile, cfg["AUGMENT_SAFE"] if profile == "safe" else cfg["AUGMENT_APP"]


def generate_batch(tasks, seed, profile, params, level):
    """Generate one batch of augmented images (runs in a worker process). tasks: [(source image path, destination path, source_id, k)]."""
    for src, dst, sid, k in tasks:
        save_png(augment_image(load_png(src), make_rng(seed, sid, f"augment_{k}"), profile, params), dst, level)
    return len(tasks)


def generate_augmented_images(ctx, tasks, batch_size=32):
    """Generate the missing augmented images (in parallel). Images already on disk are reused unless FORCE_RECOMPUTE.
    tasks: [(source image path, destination path, source_id, k)]. Returns the number of images generated."""
    import joblib

    cfg = ctx.cfg
    pending = [t for t in tasks if cfg["FORCE_RECOMPUTE"] or not Path(t[1]).exists()]
    if not pending:
        return 0
    profile, params = augment_params(cfg)
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    shared = (ctx.seed, profile, params, cfg["PNG_COMPRESS_LEVEL"])
    batches_per_round = max(1, cfg["WORKERS"]) * 4                      # batches sent per round: the progress bar updates after each round
    done = 0
    with tqdm(total=len(pending), desc="Generating augmented images", unit="image", disable=len(pending) < 300) as bar:
        par = joblib.Parallel(n_jobs=cfg["WORKERS"], backend="loky") if cfg["WORKERS"] > 1 and len(batches) > 1 else None
        try:
            if par is not None:
                par.__enter__()                                         # keep the worker processes alive between rounds
            for i in range(0, len(batches), batches_per_round):
                round_batches = batches[i:i + batches_per_round]
                counts = ([generate_batch(b, *shared) for b in round_batches] if par is None
                          else par(joblib.delayed(generate_batch)(b, *shared) for b in round_batches))
                done += sum(counts)
                bar.update(sum(counts))
        finally:
            if par is not None:
                par.__exit__(None, None, None)
    return done
