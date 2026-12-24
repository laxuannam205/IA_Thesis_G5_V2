"""Saving results: the evidence of step ② (so the committee can re-check it), grayscale PNGs + image_list.csv (output of ① → ⑥),
the CNN model + results.json (after ⑨) and DONE.json (written last, for the inventory). The identity card of the image set (image_set.py) is written with the images
and its image_set_id is recorded in results.json and DONE.json."""
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import time
import zipfile

import numpy as np
import pandas as pd

from . import __variant__, __version__
from . import dedup as dd
from . import dedup_memory
from . import image_set


def _csv(table, path, **kw):
    table.to_csv(path, encoding="utf-8-sig", **kw)      # utf-8-sig: Excel opens the file with the right encoding


def save_dedup(folder, table, result):
    """Step ②: dedup_results.csv (one row per original file, the columns of the guideline + extra columns), sensitivity_table.csv,
    jaccard_edges.csv (every pair with an exactly computed J), mixed_label_groups.csv and large_groups.csv (for manual review)."""
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    main = result["results"][result["threshold"]]
    _csv(dd.dedup_table(main), out / "dedup_results.csv", index=False)
    _csv(dd.sensitivity_table(table, result["results"], result["threshold"]), out / "sensitivity_table.csv")
    edges = result["edges"]
    _csv(pd.DataFrame({"file_i": table.filename.loc[edges.i].to_numpy(), "label_i": table.label.loc[edges.i].to_numpy(),
                       "file_j": table.filename.loc[edges.j].to_numpy(), "label_j": table.label.loc[edges.j].to_numpy(),
                       "J": edges.J.round(5).to_numpy(), "exact": edges.exact.to_numpy(),
                       "J_sample": edges.J_sample.round(5).to_numpy(), "J_minhash": edges.J_minhash.round(4).to_numpy()}),
         out / "jaccard_edges.csv", index=False)
    cols = ["group_id", "filename", "label", "group_size", "kept", "reason", "J_max", "representative", "timestamp"]
    _csv(main[main.mixed_label][cols].sort_values(["group_id", "label"]), out / "mixed_label_groups.csv", index=False)
    _csv(main[main.large_group][cols].sort_values(["group_id", "label"]), out / "large_groups.csv", index=False)
    dedup_memory.save_report(result, out)                 # dedup_memory.json: ② of this run computed or reused from the decision memory
    return sorted(p.name for p in out.glob("*.csv"))


def image_name(r, a):
    """PNG file name of one image. An ORIGINAL image keeps its file name without extension (BODMAS file names are already the SHA-256 of the sample).
    An AUGMENTED image is named by the SHA-256 of its own content (the pixel bytes): the name looks random, reveals neither the transform nor the
    source image, and the same image always gets the same name (unchanged on a re-run). Provenance is in image_list.csv (columns source_image, augmentation, aug_params)."""
    from .augment import image_hash
    return image_hash(a) if r.get("augmentation") else pathlib.Path(r.filename).stem


def save_images(folder, aug_table, images, report_every=1000):
    """GRAYSCALE IMAGE OUTPUT: every image fed to the CNN (train including the augmented images, val, test) is saved as an 8-bit single-channel PNG
    in the tree <folder>/images/<split>/<label>/<name>.png (name from image_name). The old images folder is deleted first (so images of a previous
    run never mix in). Returns a Series: row index -> image path RELATIVE to folder (e.g. images/train/worm/ab12….png),
    so the whole results folder still works after being copied to another machine / to Drive. Images not built yet are built (③ ④) while saving;
    report_every = print progress every this many images (0 = never).
    V2: when `images` is a gray_input.GrayImages (has source_file), an ORIGINAL image is the PNG of the grayscale image set copied as is (same bytes);
    only the augmented images are encoded here."""
    import shutil
    import time
    from PIL import Image
    folder = pathlib.Path(folder)
    root = folder / "images"
    if root.exists():
        shutil.rmtree(root)
    paths, t0 = {}, time.time()
    for n, (i, r) in enumerate(aug_table.iterrows(), 1):
        source = images.source_file(i) if not r.get("augmentation") and hasattr(images, "source_file") else None
        if source is not None:                       # original image of a grayscale image set: its PNG is copied
            p = root / r.split / r.label / f"{pathlib.Path(r.filename).stem}.png"
        else:
            a = np.asarray(images[i], np.uint8)
            if a.ndim != 2:
                raise ValueError(f"Image {i} is not a single-channel grayscale image: {a.shape}")
            p = root / r.split / r.label / f"{image_name(r, a)}.png"
        if p.exists():
            raise ValueError(f"Two images with the same name {p}: image {i} has the same content as an image already saved")
        p.parent.mkdir(parents=True, exist_ok=True)
        if source is not None:
            shutil.copyfile(source, p)
        else:
            Image.fromarray(a).save(p)               # 2-D uint8 array -> PNG mode "L" (8-bit grayscale)
        paths[i] = p.relative_to(folder).as_posix()
        if report_every and (n % report_every == 0 or n == len(aug_table)):
            print(f"  saved {n:,}/{len(aug_table):,} images · {time.time() - t0:.0f} s", flush=True)
    return pd.Series(paths, name="image_path")


IMAGES_ZIP = "images.zip"


def save_images_zip(images_root, folder, manifest=None):
    """Colab: packs the tree <images_root>/images/ (written by save_images on the local disk) into ONE stored zip <folder>/images.zip (members
    images/<split>/<label>/<name>.png = the image_path values of image_list.csv). Writing and later reading one large file on Drive is fast; thousands
    of small files cost about 0.6 s each to read back. The zip is built on the local disk, copied under a temporary name, then renamed. A loose
    <folder>/images/ tree left by an earlier run is removed afterwards (it would not match the new image_list.csv).
    manifest: the dict of image_set.describe (what the images were built from). It is completed with the index of the images just written (member name, size,
    CRC-32 → image_set_id), stored as the member images_manifest.json of the zip and as <folder>/images_manifest.json: the identity card of the image set,
    checked before ⑦ runs again on these images. Returns a dict (file, n_images, bytes, seconds, manifest)."""
    images_root, out = pathlib.Path(images_root), pathlib.Path(folder)
    if images_root.resolve() == out.resolve():
        raise ValueError("save_images_zip: images_root must be another folder than the results folder")
    out.mkdir(parents=True, exist_ok=True)
    t0, n, tmp = time.time(), 0, images_root / "_images_zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:          # PNG is already compressed: stored as is
        for f in sorted((images_root / "images").rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(images_root).as_posix())
                n += 1
        if manifest is not None:                                      # the CRC-32 of every member is known once it is written: no image is read again
            manifest = image_set.build(manifest, [(i.filename, i.file_size, i.CRC) for i in z.infolist() if image_set.is_image_member(i.filename)])
            z.writestr(image_set.MANIFEST, image_set.dumps(manifest))
    n_bytes = tmp.stat().st_size
    try:
        shutil.copyfile(tmp, out / (IMAGES_ZIP + ".tmp"))
        os.replace(out / (IMAGES_ZIP + ".tmp"), out / IMAGES_ZIP)
    finally:
        tmp.unlink(missing_ok=True)
    if (out / "images").is_dir():
        shutil.rmtree(out / "images")
    if manifest is not None:
        image_set.write(out, manifest)
    else:
        (out / image_set.MANIFEST).unlink(missing_ok=True)            # a card left by an earlier run would not describe this zip
    return {"file": IMAGES_ZIP, "n_images": n, "bytes": n_bytes, "seconds": round(time.time() - t0, 1), "manifest": manifest}


def count_images(folder):
    """Number of PNGs of a results folder: the members of images.zip when it exists, else the files of the loose images/ tree."""
    out = pathlib.Path(folder)
    if (out / IMAGES_ZIP).is_file():
        with zipfile.ZipFile(out / IMAGES_ZIP) as z:
            return sum(1 for name in z.namelist() if name.startswith("images/") and name.lower().endswith(".png"))
    return sum(1 for _ in (out / "images").rglob("*.png")) if (out / "images").is_dir() else 0


LIST_COLUMNS = ["filename", "label", "split", "augmentation", "aug_params", "source_image", "timestamp", "file_size", "prediction", "path", "image_path"]


def save_image_list(folder, aug_table):
    """image_list.csv: one row per grayscale image (index id, original file, family, split, augmentation, parameters, source image, PNG path;
    plus the prediction column when available). Written right after the images are saved (⑥) so the images on disk and the table always match; rewritten after ⑨ with the predicted family."""
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    _csv(aug_table[[c for c in LIST_COLUMNS if c in aug_table]], out / "image_list.csv", index_label="id")
    return "image_list.csv"


def save_model(folder, model):
    """Saves the Keras CNN -> model.keras (architecture and weights)."""
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "model.keras"))
    return "model.keras"


def save_model_and_metrics(folder, config, model, aug_table, cnn_classes, split_results, history, funnel, sensitivity=None, extra=None):
    """model.keras (CNN), image_list.csv (per image: original file, family, split, augmentation, predicted family, PNG path),
    results.json (code version + parameters + image counts after each step + val / test results + training history).
    extra: dict added to results.json (V2: run name, dataset, the grayscale image set the run read)."""
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    save_model(out, model)
    pred = pd.concat([pd.Series([cnn_classes[d] for d in r["prediction"]], index=r["index"]) for r in split_results.values()])
    save_image_list(out, aug_table.assign(prediction=pred))
    content = {"deepgray": __version__, "variant": __variant__, **(extra or {}), "params": config.to_dict(),
               "image_counts": {k: int(v) for k, v in funnel.items()}, "classes": list(cnn_classes)}
    card = image_set.read(out)                                # identity card of the images this model was trained on (None: images of an older build)
    if card is not None:
        content["image_set"] = {"image_set_id": card.get("image_set_id"), "created": card.get("created"), "n_images": card.get("n_images"),
                                "dataset": card.get("identity", {}).get("dataset"), "split_method": card.get("identity", {}).get("split_method")}
    if sensitivity is not None:
        content["sensitivity_table"] = {str(k): {c: int(x) for c, x in v.items()} for k, v in sensitivity.T.to_dict().items()}
    content.update({t: r["metrics"] for t, r in split_results.items()})
    content["train_history"] = history
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False, indent=1, default=str)
    return sorted(p.name for p in out.iterdir())


def _sha256_file(p, block=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def save_done(folder, note=""):
    """DONE.json: written LAST, once every result file is on disk — time, size + SHA-256 of results.json, model.keras, image_list.csv,
    dedup_results.csv and the number of PNGs in images.zip (or in the loose images/ tree). The inventory cell reads this file to know that the run completed."""
    out = pathlib.Path(folder)
    files = {}
    for name in ("results.json", "model.keras", "image_list.csv", "dedup_results.csv"):
        p = out / name
        if p.is_file():
            files[name] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
    content = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "deepgray": __version__, "variant": __variant__,
               "n_png": count_images(out), "image_set_id": (image_set.read(out) or {}).get("image_set_id"),
               "files": files, "note": note}
    (out / "DONE.json").write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    return content


OLD_STEP_KEYS = (("⑦ Train after augmentation", "⑥ Train after augmentation"), ("⑥ ↳ ", "⑤ ↳ "),
                 ("⑤ No undersampling (7.1 augments: ", "⑥ No undersampling (augmented: "), ("⑤ After balancing", "⑤ Undersampled before the split"))


def current_step_names(counts):
    """image_counts of a results.json written before the step renumbering of 2026-11-24 (old ⑤ balance / ⑥ split / 7.1 augment / 7.2 train) with the keys
    renamed to today's step numbers (⑤ split / ⑥ balancing by augmentation / ⑦ train); the values are untouched. Today's keys pass through unchanged."""
    if not any(k.startswith("⑦") for k in counts):
        return dict(counts)
    out = {}
    for k, v in counts.items():
        for old, new in OLD_STEP_KEYS:
            if k.startswith(old):
                k = new + k[len(old):]
                break
        out[k] = v
    return out
