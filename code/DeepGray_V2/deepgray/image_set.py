"""Identity card of an image set (2026-12-05): which grayscale images a results folder holds, so that ⑦ → ⑨ can be run again on EXISTING images
(MODE = "reuse_images") without mixing up two image sets (another dataset, another split method, other parameters of ① → ⑥, a folder holding two runs).

Written at the end of ⑥ as <results_dir>/images_manifest.json, and as the member images_manifest.json of images.zip (so the zip keeps its identity when moved):
  identity        what the images were built FROM: dataset name, code build, split method, every Config parameter of ① → ⑥, the SHA-256 of the timestamp table,
                  of the drop / keep lists and of the file list. Compared key by key with the current configuration before training: one difference stops the run.
  code            SHA-256 of the deepgray modules of ① → ⑥ (line ends normalised). A difference is reported as a warning.
  index_sha256    what the images ARE: SHA-256 over the sorted lines "<member name>\\t<size>\\t<CRC-32>" of every image images/<split>/<family>/<name>.png. The member
                  name carries the split and the family, the CRC-32 the pixels, so two sets that differ by one image, one label or one split have different values.
                  On a zip it is recomputed from the zip index alone (no image is read). image_set_id = its first 12 characters.
  counts          images per split and family; image_counts = the files / images left after each step of ① → ⑥ (the funnel of the ✅ cell).
"""
import datetime
import hashlib
import json
import pathlib
import zipfile
import zlib

from . import __variant__, __version__

MANIFEST = "images_manifest.json"
IMAGES_ZIP = "images.zip"
FORMAT = 1
STAGE1_PARAMS = ("classes", "max_per_class", "n_gram", "threshold", "k_minhash", "minhash", "keep_rule", "mixed_label", "dedup_method", "large_group",
                 "drop_large_groups", "variance", "image_size", "undersample", "augment_threshold", "augment_cap", "split_ratio", "augmentation", "seed")
LEGACY_PARAMS = {"params.augment_cap": None}   # a manifest written before a parameter existed was built with this value (augment_cap: no limit before 2026-12-05)
STAGE1_FILES = ("timestamp_file", "drop_list", "keep_list")           # compared by content, not by path (the path differs between machines)
STAGE1_CODE = ("data", "dedup", "grayscale", "pca", "split", "balance", "augment")
SPLITS = ("train", "val", "test")


def _sha256_file(p, block=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def _file_id(path):
    """{name, sha256} of a small input file; None when no file is set; sha256 None when the file cannot be read."""
    if not path:
        return None
    p = pathlib.Path(path)
    return {"name": p.name, "sha256": _sha256_file(p) if p.is_file() else None}


def _plain(v):
    return json.loads(json.dumps(v, default=str))                     # tuples -> lists, exactly what a manifest read back from disk holds


def identity(cfg, dataset, file_list=None, list_only=None):
    """What the images are built from, for the configuration `cfg`: compared key by key with the identity saved in a manifest."""
    return _plain({
        "dataset": dataset, "deepgray": __version__, "variant": __variant__,
        "split_method": "random" if getattr(cfg, "split_method", "temporal") == "random" or not cfg.timestamp_file else "temporal",   # no timestamp table: every class is split at random
        "params": {k: getattr(cfg, k) for k in STAGE1_PARAMS},
        "files": {k: _file_id(getattr(cfg, k)) for k in STAGE1_FILES},
        "file_list": _file_id(file_list), "list_only": list_only})


def code():
    """{module: SHA-256 of its source with the line ends normalised} for the deepgray modules of ① → ⑥."""
    here = pathlib.Path(__file__).resolve().parent
    return {m: hashlib.sha256((here / f"{m}.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest() for m in STAGE1_CODE}


def describe(cfg, dataset, file_list=None, list_only=None, image_counts=None, **info):
    """The part of a manifest known before the images are indexed (given to save_results.save_images_zip or to write_for_tree).
    image_counts: {step label: count} of ① → ⑥; info: anything else worth recording (e.g. input_fingerprint, split_method_per_class)."""
    evidence = pathlib.Path(cfg.results_dir) / "dedup_results.csv" if cfg.results_dir else None
    return {"format": FORMAT, "identity": identity(cfg, dataset, file_list, list_only), "code": code(),
            "image_counts": {str(k): int(v) for k, v in (dict(image_counts) if image_counts is not None else {}).items()},
            "dedup_results_sha256": _sha256_file(evidence) if evidence and evidence.is_file() else None,
            "info": _plain(info)}


# ----------------------------------------------------------------------------------------- the images themselves
def is_image_member(name):
    parts = name.split("/")
    return len(parts) == 4 and parts[0] == "images" and parts[1] in SPLITS and name.lower().endswith(".png")


def zip_entries(zip_file):
    """[(member name, size, CRC-32)] of the images of a zip, read from the zip index (no image is read)."""
    with zipfile.ZipFile(zip_file) as z:
        return [(i.filename, i.file_size, i.CRC) for i in z.infolist() if not i.is_dir() and is_image_member(i.filename)]


def tree_entries(root):
    """The same list for a loose tree <root>/images/<split>/<family>/*.png (every file is read once for its CRC-32)."""
    root, out = pathlib.Path(root), []
    for f in sorted((root / "images").rglob("*")):
        name = f.relative_to(root).as_posix()
        if f.is_file() and is_image_member(name):
            out.append((name, f.stat().st_size, zlib.crc32(f.read_bytes())))
    return out


def index_sha256(entries):
    return hashlib.sha256("\n".join(sorted(f"{n}\t{s}\t{c & 0xFFFFFFFF:08x}" for n, s, c in entries)).encode("utf-8")).hexdigest()


def counts(entries):
    """{split: {family: number of images}} from the member names."""
    out = {s: {} for s in SPLITS}
    for name, _, _ in entries:
        _, split, label, _ = name.split("/")
        out[split][label] = out[split].get(label, 0) + 1
    return {s: dict(sorted(v.items())) for s, v in out.items()}


def build(base, entries):
    """Complete manifest: `base` (from describe) + the index of the images."""
    digest = index_sha256(entries)
    return {**base, "image_set_id": digest[:12], "index_sha256": digest, "n_images": len(entries), "counts": counts(entries),
            "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}


def dumps(manifest):
    return json.dumps(manifest, ensure_ascii=False, indent=1)


def write(results_dir, manifest):
    out = pathlib.Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).write_text(dumps(manifest), encoding="utf-8")
    return manifest


def write_for_tree(results_dir, base):
    """Local machine (loose <results_dir>/images/ tree, no zip): index the files and write the manifest next to them."""
    return write(results_dir, build(base, tree_entries(results_dir)))


def read(results_dir):
    """The manifest of a results folder: the file next to the images, else the member of images.zip; None when there is none (images of an older build)."""
    out = pathlib.Path(results_dir)
    try:
        if (out / MANIFEST).is_file():
            return json.loads((out / MANIFEST).read_text(encoding="utf-8"))
        if (out / IMAGES_ZIP).is_file():
            with zipfile.ZipFile(out / IMAGES_ZIP) as z:
                if MANIFEST in z.namelist():
                    return json.loads(z.read(MANIFEST).decode("utf-8"))
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return None


# ----------------------------------------------------------------------------------------- checks
def verify(results_dir, manifest=None):
    """Do the images of the folder match the manifest? Returns a list of problems (empty = they match). With images.zip only the zip index is read."""
    out = pathlib.Path(results_dir)
    m = manifest or read(out)
    if m is None:
        return [f"no {MANIFEST} in {out} (images built by an older code build, or ⑥ did not finish)"]
    problems = []
    if (out / IMAGES_ZIP).is_file():
        try:
            entries = zip_entries(out / IMAGES_ZIP)
            with zipfile.ZipFile(out / IMAGES_ZIP) as z:
                inside = json.loads(z.read(MANIFEST).decode("utf-8")) if MANIFEST in z.namelist() else None
        except (OSError, ValueError, zipfile.BadZipFile) as e:
            return [f"{IMAGES_ZIP} cannot be read: {e}"]
        if inside is not None and inside.get("index_sha256") != m.get("index_sha256"):
            problems.append(f"{MANIFEST} next to {IMAGES_ZIP} is image set {m.get('image_set_id')}, the one inside the zip is {inside.get('image_set_id')}: the folder holds files of two runs")
    elif (out / "images").is_dir():
        entries = tree_entries(out)
    else:
        return [f"no {IMAGES_ZIP} and no images/ tree in {out}"]
    if len(entries) != m.get("n_images"):
        problems.append(f"{len(entries):,} images found, the manifest says {m.get('n_images'):,}")
    if index_sha256(entries) != m.get("index_sha256"):
        problems.append(f"the images are not those of the manifest (index {index_sha256(entries)[:12]}, manifest {m.get('image_set_id')}): the folder holds files of two runs or was modified")
    csv = out / "image_list.csv"
    if csv.is_file():
        import pandas as pd
        listed = set(pd.read_csv(csv, encoding="utf-8-sig", usecols=["image_path"]).image_path)
        names = {n for n, _, _ in entries}
        if listed != names:
            problems.append(f"image_list.csv does not list the same images ({len(listed - names):,} rows without an image, {len(names - listed):,} images without a row)")
    else:
        problems.append("image_list.csv is missing")
    return problems


def _flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def compare(manifest, current):
    """Differences between the identity saved in the manifest and the identity of the current configuration: ['key: images <a> · configuration <b>']."""
    saved, current = dict(manifest.get("identity") or {}), dict(current)
    for k in ("dataset", "file_list", "list_only"):                   # not stated on this side (local machine, run_pipeline.py): not compared
        if current.get(k) is None:
            saved.pop(k, None), current.pop(k, None)
    a, b = _flat(saved), _flat(current)
    if a:                                                              # an older manifest: the parameters it does not name had their old value
        a = {**{k: v for k, v in LEGACY_PARAMS.items() if k not in a}, **a}
    return [f"{k}: images built with {a.get(k)!r} · current configuration {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def card(manifest, results_dir=None):
    """Text frame naming the image set (printed before training)."""
    i, c = manifest.get("identity", {}), manifest.get("counts", {})
    p = i.get("params", {})
    lines = [f"IMAGE SET {manifest.get('image_set_id')} · created {manifest.get('created')}" + (f" · {results_dir}" if results_dir else ""),
             f"dataset {i.get('dataset')} · {len(p.get('classes') or [])} classes · split {i.get('split_method')} {p.get('split_ratio')} seed {p.get('seed')} · code {i.get('deepgray')} ({i.get('variant')})",
             f"② {p.get('dedup_method')} τ = {p.get('threshold')} n = {p.get('n_gram')} · ③ ④ PCA {p.get('variance')} → {p.get('image_size')} px · ⑥ augment families < {p.get('augment_threshold')} files, cap {p.get('augment_cap')}",
             f"{manifest.get('n_images'):,} images: " + " · ".join(f"{s} {sum(c.get(s, {}).values()):,}" for s in SPLITS)]
    width = max(len(x) for x in lines)
    return "\n".join(["┌" + "─" * (width + 2) + "┐"] + [f"│ {x.ljust(width)} │" for x in lines] + ["└" + "─" * (width + 2) + "┘"])


def check(results_dir, cfg, dataset, file_list=None, list_only=None, require=True):
    """Before ⑦ runs on existing images: reads the manifest, checks that the images of the folder are those of the manifest and that they were built with the
    current configuration of ① → ⑥. Any difference raises RuntimeError naming every differing key. A difference in the code of ① → ⑥, or step ② evidence of
    another run in the folder, is printed as a warning. Returns the manifest (None when there is none and require is False)."""
    m = read(results_dir)
    if m is None:
        if require:
            raise RuntimeError(f"No {MANIFEST} in {results_dir}: this folder has no image set written by this code build. Run MODE = \"full_run\" once "
                               "(① → ⑥ build the images and write their identity card), then MODE = \"reuse_images\" can train on them again.")
        print(f"⚠ No {MANIFEST} in {results_dir}: the existing images cannot be checked against the configuration (images of an older code build)")
        return None
    errors = verify(results_dir, m) + compare(m, identity(cfg, dataset, file_list, list_only))
    if errors:
        raise RuntimeError(f"The images in {results_dir} (image set {m.get('image_set_id')}, created {m.get('created')}) cannot be used with this configuration:\n  - "
                           + "\n  - ".join(errors) + "\nPoint RESULTS_NAME (cell 0.1) to the right results folder, set the ⚙️ parameters back, or run MODE = \"full_run\" to build the images again.")
    now = code()
    changed = sorted(k for k in set(now) | set(m.get("code", {})) if now.get(k) != m.get("code", {}).get(k))
    if changed:
        print(f"⚠ deepgray/{', '.join(c + '.py' for c in changed)} differ(s) from the code that built these images: if the change affects ① → ⑥, build the images again (MODE = \"full_run\")")
    evidence = pathlib.Path(results_dir) / "dedup_results.csv"
    if m.get("dedup_results_sha256") and evidence.is_file() and _sha256_file(evidence) != m["dedup_results_sha256"]:
        print("⚠ dedup_results.csv of this folder is not the one written with these images: a later run of ① → ⑥ stopped before ⑥. The step ② files and the replayed outputs of ① → ⑥ "
              "may describe that later run, not these images")
    print(card(m, results_dir))
    return m


def check_local(local_root, manifest):
    """After images.zip was unpacked to the local disk (zipfile checked the CRC-32 of every member it wrote): the images per split and family on the disk must be
    those of the manifest. Raises RuntimeError otherwise."""
    root, found = pathlib.Path(local_root), {s: {} for s in SPLITS}
    for s in SPLITS:
        if (root / "images" / s).is_dir():
            for d in sorted(x for x in (root / "images" / s).iterdir() if x.is_dir()):
                n = sum(1 for f in d.iterdir() if f.is_file() and f.name.lower().endswith(".png"))
                if n:
                    found[s][d.name] = n
    if found != manifest.get("counts"):
        raise RuntimeError(f"The images in {root / 'images'} are not those of image set {manifest.get('image_set_id')}: on disk {found}, manifest {manifest.get('counts')}. "
                           f"Delete {root / 'images'} and run this cell again")
    return True
