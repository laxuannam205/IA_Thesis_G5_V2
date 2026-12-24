"""Grayscale image set = the output of steps ① → ④ on the main machine and the INPUT of the Colab notebook (V2, 2026-12-09).

Layout of one set (written by write_set, read by fetch / read_table):

    <set folder>/images/<label>/<file name without extension>.png    512 × 512, 8-bit, 1 channel: the image of one file kept by ② after ③ (grayscale) and ④ (PCA + resize)
    <set folder>/image_table.csv     one row per image, in the order of the ① table: id, filename, label, file_size, timestamp, sha256, W, H, k, image + the ② columns
    <set folder>/image_set.json      identity card: what the images were built from (① ② counts, parameters, code version) + a fingerprint of the image files
    <set folder>/gray_images.zip     the three items above in ONE stored zip: the file that goes to Drive (reading one small file from Drive costs about 0.6 s)

Colab: fetch() copies gray_images.zip to the local disk in one read and unpacks it; read_table() gives the table of ⑤; GrayImages is the image store of ⑥
(same interface as pca.ImageStore, but an image is read from its PNG instead of being built from the bytes of the PE file).

From 2026-12-10 a new set is not given a zip of its own: it is written as one folder of the shared zip dataset/anhxam.zip, the ONE input file of the notebook
(write_set(..., shared_zip=...), fetch(<anhxam.zip>, dest, member)):

    anhxam.zip/<set name>/images/<label>/<stem>.png · anhxam.zip/<set name>/image_table.csv · anhxam.zip/<set name>/image_set.json
"""
import datetime
import hashlib
import json
import pathlib
import re
import shutil
import time
import zipfile

import numpy as np
import pandas as pd

ZIP = "gray_images.zip"
TABLE = "image_table.csv"
CARD = "image_set.json"
PROGRESS = "_build_progress.csv"
FORMAT = 1
TABLE_COLUMNS = ["filename", "label", "file_size", "timestamp", "sha256", "W", "H", "k", "image",
                 "group_id", "group_size", "mixed_label", "large_group", "J_max", "representative"]


class GrayInputError(ValueError):
    """The image set is missing, incomplete or not the one its identity card describes."""


# =====================================================================================
# Fingerprint of the image files
# =====================================================================================
def _is_image(name):
    parts = name.split("/")
    return (len(parts) == 3 and parts[0] == "images" and name.lower().endswith(".png")
            and not any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts))


def index_sha256(entries):
    """SHA-256 of the sorted lines "<member name>\\t<size>\\t<CRC-32>" of the images: equal for a zip and for the folder it was unpacked to."""
    lines = sorted(f"{name}\t{size}\t{crc & 0xFFFFFFFF:08x}" for name, size, crc in entries)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _prefix(member):
    """Folder of one set inside a shared zip ("<member>/"); "" for a zip that holds one set at its root."""
    if member is None:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", str(member)):
        raise GrayInputError(f"{member!r} is not the name of an image set (letters, digits, '_' and '-')")
    return f"{member}/"


def _image_entries(infos, prefix=""):
    """(name inside the set, size, CRC-32) of the images of one set among the members of a zip."""
    return [(i.filename[len(prefix):], i.file_size, i.CRC) for i in infos if i.filename.startswith(prefix) and _is_image(i.filename[len(prefix):])]


def zip_entries(zip_file, member=None):
    with zipfile.ZipFile(zip_file) as z:
        return _image_entries(z.infolist(), _prefix(member))


def zip_sets(zip_file):
    """Names of the image sets held by a shared zip (the folders with an identity card)."""
    with zipfile.ZipFile(zip_file) as z:
        return sorted(n[:-len(CARD) - 1] for n in z.namelist() if n.count("/") == 1 and n.endswith("/" + CARD))


# =====================================================================================
# Main machine: write one set (end of step ④)
# =====================================================================================
def image_rel(label, filename):
    """Path of the image of one file inside the set: images/<label>/<file name without extension>.png."""
    return f"images/{label}/{pathlib.Path(filename).stem}.png"


def progress_tag(card):
    """First line of _build_progress.csv: what the images of a build are made with (PCA variance, image size, library versions). The resize of step ④ depends on
    the Pillow version (measured 2026-12-09: 11.3.0 and 12.3.0 give the same images, 13.0.0 differs by 1 gray level in images wider than the target size)."""
    p = card.get("params", {})
    tag = {"variance": p.get("variance"), "image_size": p.get("image_size"), "libraries": card.get("libraries", {})}
    if p.get("pca_output", "reconstruct") != "reconstruct":       # the other output of step ④ gives other images
        tag["pca_output"] = p["pca_output"]
    return "# " + json.dumps(tag, sort_keys=True)


def start_progress(out_dir, tag):
    """Makes <out_dir> ready for a build and returns {image name: (SHA-256 of the PE file, k)} of an interrupted build that can be continued.
    _build_progress.csv = `tag`, then one line "<image name>\\t<SHA-256>\\t<k>" per image written. A file with another tag (other parameters or library
    versions), or an images/ folder without that file (an earlier finished build), is not continued: its images are removed and built again."""
    out = pathlib.Path(out_dir)
    root, progress = out / "images", out / PROGRESS
    lines = progress.read_text(encoding="utf-8").splitlines() if progress.is_file() and root.is_dir() else []
    done = {}
    if lines and lines[0] == tag:
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) == 3:
                done[parts[0]] = (parts[1], int(parts[2]))
        return done
    if lines:
        print(f"⚠ The interrupted build in {out} was made with other parameters or library versions: its images are built again", flush=True)
    if root.exists():
        shutil.rmtree(root)
    out.mkdir(parents=True, exist_ok=True)
    progress.write_text(tag + "\n", encoding="utf-8")
    return done


def write_set(out_dir, name, table, images, card, report_every=500, shared_zip=None):
    """Writes the image of every row of `table` (the files kept by ②, in the order of the ① table) as <out_dir>/images/<label>/<stem>.png, then image_table.csv,
    image_set.json and gray_images.zip. `images` = pca.ImageStore (the image of a row is built here: ③ → ④); `card` = dict describing ① ② (steps, params, source).
    A build that was interrupted resumes (start_progress): the images already written with the same parameters and library versions are not built again.
    shared_zip = path of anhxam.zip: no gray_images.zip is written; the set becomes the folder <name>/ of that zip (an earlier <name>/ is replaced, the
    other sets of the zip are carried over as they are). The fingerprint of the card is the same in both layouts (names without the folder).
    Returns the completed card."""
    from PIL import Image
    out = pathlib.Path(out_dir)
    progress = out / PROGRESS
    done = start_progress(out, progress_tag(card))
    if done:
        print(f"  resuming an interrupted build: {len(done):,} images already written", flush=True)
    rows, seen, t0 = [], set(), time.time()
    with open(progress, "a", encoding="utf-8") as log:
        for n, (i, r) in enumerate(table.iterrows(), 1):
            rel = image_rel(r.label, r.filename)
            p = out / rel
            if rel in seen:
                raise ValueError(f"Two files of class {r.label} give the same image name {p.name}")
            seen.add(rel)
            sha = str(r.get("sha256", ""))
            if rel in done and done[rel][0] == sha and p.is_file():
                k = done[rel][1]                           # written before the interruption, for the same file content
            else:
                a = np.asarray(images[i], np.uint8)
                if a.ndim != 2:
                    raise ValueError(f"Image of {r.filename} is not a single-channel grayscale image: {a.shape}")
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(a).save(p)                 # 2-D uint8 array -> PNG mode "L"
                k = int(images.k.get(i))
                log.write(f"{rel}\t{sha}\t{k}\n")
                log.flush()
            rows.append({"id": i, **{c: r[c] for c in TABLE_COLUMNS if c in r.index and c != "image"}, "k": k, "image": rel})
            if report_every and (n % report_every == 0 or n == len(table)):
                print(f"  ③ ④ built and saved {n:,}/{len(table):,} images · {time.time() - t0:.0f} s", flush=True)
    lst = pd.DataFrame(rows).set_index("id")
    lst = lst[[c for c in TABLE_COLUMNS if c in lst]]
    lst.to_csv(out / TABLE, encoding="utf-8-sig", index_label="id")
    prefix = _prefix(name) if shared_zip else ""
    zip_file = pathlib.Path(shared_zip) if shared_zip else out / ZIP
    zip_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_file.with_name(zip_file.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:          # PNG is already compressed: stored as is
        if shared_zip and zip_file.is_file():                         # the other sets of the shared zip are carried over as they are
            with zipfile.ZipFile(zip_file) as old:
                for info in old.infolist():
                    if not info.is_dir() and not info.filename.startswith(prefix):
                        z.writestr(zipfile.ZipInfo(info.filename, info.date_time), old.read(info))
        for rel in lst.image:
            z.write(out / rel, prefix + rel)
        entries = _image_entries(z.infolist(), prefix)
        card = {"format": FORMAT, "name": name, **card, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "n_images": len(lst), "classes": {l: int(v) for l, v in lst.label.value_counts().sort_index().items()},
                "image_bytes": int(sum(e[1] for e in entries)), "index_sha256": index_sha256(entries)}
        z.write(out / TABLE, prefix + TABLE)
        z.writestr(prefix + CARD, json.dumps(card, ensure_ascii=False, indent=1, default=str))
    (out / CARD).write_text(json.dumps(card, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(zip_file)
    progress.unlink(missing_ok=True)                       # the set is complete
    return card


# =====================================================================================
# Colab: bring one set to the local disk, read it
# =====================================================================================
def read_card(folder):
    p = pathlib.Path(folder) / CARD
    if not p.is_file():
        raise GrayInputError(f"No {CARD} in {folder}: this folder is not a grayscale image set built by build_gray_images.py")
    return json.loads(p.read_text(encoding="utf-8"))


def fetch(source, dest, member=None):
    """Brings one image set from `source` (Drive) to the folder `dest` of the local disk and returns dest.
    - member = None (the sets of 2026-12-09): `source` = the folder of the set, or its gray_images.zip. The zip is copied in one read, checked against its
      identity card (fingerprint of the member index) and unpacked. Done once per zip (a marker file records its size and time).
      No zip but a loose <source>/images/ tree with image_table.csv and image_set.json (main machine): used in place, nothing is copied (dest is ignored).
    - member = "<set name>" (from 2026-12-10): `source` = anhxam.zip, the one zip that holds every new set in a folder of its own. The zip is copied in one
      read and only the folder <member>/ is checked and unpacked. A folder `source` with a loose <member>/ tree is used in place."""
    source, dest = pathlib.Path(source), pathlib.Path(dest)
    prefix, t0 = _prefix(member), time.time()
    if member is None and source.suffix.lower() != ".zip":
        zip_file, loose = source / ZIP, source                       # the folder of one set
    else:
        zip_file, loose = source, (source.parent if member is None else source / member)
    if not zip_file.is_file():
        if (loose / "images").is_dir() and (loose / TABLE).is_file() and (loose / CARD).is_file():
            print(f"Image set read in place (loose folder): {loose}")
            return str(loose)
        if member is None:
            raise GrayInputError(f"No grayscale image set in {loose}: expected {ZIP} (built on the main machine by build_gray_images.py and uploaded to this folder)")
        raise GrayInputError(f"No image input at {source}: expected the zip of the grayscale image sets (built on the main machine by "
                             f"build_gray_images.py {member} --zip and uploaded to this path)")
    stat = zip_file.stat()
    stamp, marker = f"{stat.st_size}:{int(stat.st_mtime)}" + (f":{member}" if member is not None else ""), dest / ".gray_images_unpacked"
    if (dest / "images").is_dir() and marker.is_file() and marker.read_text(encoding="utf-8") == stamp:
        print(f"Images of {zip_file}{f' [{member}]' if member is not None else ''} already unpacked in {dest}")
        return str(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    tmp = dest / "_gray_images.tmp"
    try:
        shutil.copyfile(zip_file, tmp)
        with zipfile.ZipFile(tmp) as z:
            names = set(z.namelist())
            if prefix + CARD not in names or prefix + TABLE not in names:
                if member is None:
                    raise GrayInputError(f"{zip_file} holds no {CARD} / {TABLE}: not a grayscale image set built by build_gray_images.py")
                found = sorted(n[:-len(CARD) - 1] for n in names if n.count("/") == 1 and n.endswith("/" + CARD))
                raise GrayInputError(f"{zip_file} holds no image set {member!r} (it holds: {', '.join(found) or 'no image set'}): build it on the main machine "
                                     f"(build_gray_images.py {member} --zip) and upload the zip again")
            card = json.loads(z.read(prefix + CARD).decode("utf-8"))
            entries = _image_entries(z.infolist(), prefix)
            if len(entries) != card["n_images"] or index_sha256(entries) != card["index_sha256"]:
                raise GrayInputError(f"{zip_file}: the images are not those of its identity card ({len(entries):,} images, the card says {card['n_images']:,}): "
                                     "the upload is incomplete or the zip was changed; upload it again")
            for info in z.infolist():
                rel = info.filename[len(prefix):] if info.filename.startswith(prefix) else ""
                if _is_image(rel) or rel in (CARD, TABLE):          # member names are data: only these shapes are written
                    target = dest.joinpath(*rel.split("/"))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(target, "wb") as f:
                        shutil.copyfileobj(src, f, 1 << 20)
    finally:
        tmp.unlink(missing_ok=True)
    marker.write_text(stamp, encoding="utf-8")
    if member is None:
        print(f"Unpacked {len(entries):,} grayscale images ({stat.st_size / 2**20:,.0f} MB) from {zip_file} to {dest} · {time.time() - t0:.0f} s")
    else:
        print(f"Unpacked the image set {member}: {len(entries):,} grayscale images ({card['image_bytes'] / 2**20:,.0f} MB of the {stat.st_size / 2**20:,.0f} MB "
              f"of {zip_file}) to {dest} · {time.time() - t0:.0f} s")
    return str(dest)


def read_table(folder, classes=None, max_per_class=None, seed=42):
    """The table of the image set in the order of the ① table (index = id): filename, label, file_size, timestamp (UTC), sha256, W, H, k, the ② columns,
    image (relative path) and path (absolute path of the PNG). classes: keep only these labels (BODMAS-5 = 5 classes of the BODMAS-8 set), order unchanged.
    max_per_class: trial run, at most this many images per class (seeded). Every PNG of the table must exist."""
    root = pathlib.Path(folder)
    if not (root / TABLE).is_file():
        raise GrayInputError(f"No {TABLE} in {root}")
    table = pd.read_csv(root / TABLE, encoding="utf-8-sig", index_col="id", dtype={"filename": str, "label": str, "sha256": str, "representative": str})
    table["timestamp"] = pd.to_datetime(table.timestamp, utc=True)
    if classes is not None:
        missing = sorted(set(classes) - set(table.label))
        if missing:
            raise GrayInputError(f"The image set in {root} has no class {missing} (it has {sorted(table.label.unique())})")
        table = table[table.label.isin(list(classes))]
    if max_per_class is not None:
        rng = np.random.default_rng(seed)
        keep = [i for _, g in table.groupby("label") for i in (g.index if len(g) <= max_per_class else rng.choice(g.index.to_numpy(), max_per_class, replace=False))]
        table = table[table.index.isin(keep)]                      # row order unchanged
    table = table.assign(path=[str(root / p) for p in table.image])
    absent = [p for p in table.path if not pathlib.Path(p).is_file()]
    if absent:
        raise GrayInputError(f"{len(absent):,}/{len(table):,} images of {TABLE} are not in {root / 'images'} (e.g. {absent[0]})")
    return table


def read_png(path, size=512):
    """One image of the set as a uint8 array (size × size). Anything else than an 8-bit single-channel PNG of that size is an error naming the file."""
    from PIL import Image
    with Image.open(path) as im:
        if im.mode != "L" or im.size != (size, size):
            raise GrayInputError(f"{path}: expected an 8-bit grayscale image of {size}×{size}, found mode {im.mode}, size {im.size}")
        return np.array(im)


class GrayImages(dict):
    """Image store of ⑥ for a grayscale image set: GrayImages[row index] = the 512 × 512 image, READ from its PNG the first time it is needed.
    Same interface as pca.ImageStore (rebuild, keep, k, cache), so augment.augment_train and save_results.save_images work unchanged:
    rebuild[index] = function recreating an augmented image from its original; keep = None keeps every image read in RAM, a set of indices keeps only those rows.
    source_file(index) = the PNG of an original image (save_images copies it instead of decoding and encoding it again)."""

    def __init__(self, table, size=512, keep=None):
        super().__init__()
        self.path, self.size = table.path.to_dict(), size
        self.k = table.k.to_dict() if "k" in table else {}
        self.rebuild = {}
        self.keep = keep
        self.cache = None

    def __missing__(self, i):
        if i in self.rebuild:
            return self.rebuild[i]()
        a = read_png(self.path[i], self.size)
        if self.keep is None or i in self.keep:
            self[i] = a
        return a

    def source_file(self, i):
        return self.path.get(i)


def step_counts(card, table):
    """Files / images left after ① → ④ for the run that reads `table` from the set of `card`: the ① ② counts recorded on the main machine, then the images
    this run takes (all the classes of the set, or some of them)."""
    n_set, n_run = len(card.get("classes", {})), table.label.nunique()
    which = f"{n_run} classes" if n_run == n_set else f"{n_run} of the {n_set} classes"
    return {**{k: int(v) for k, v in card.get("steps", {}).items()}, f"④ Grayscale images read by this run ({which})": int(len(table))}


def card_summary(card):
    """The part of the identity card recorded in results.json (step4 = the output of step ④, recorded by the sets that do not use the default one)."""
    return {k: card.get(k) for k in ("name", "title", "created", "n_images", "index_sha256", "steps", "dedup") + (("step4",) if card.get("step4") else ())}


def describe(card):
    """A few lines describing an image set from its identity card."""
    steps = " → ".join(f"{k}: {v:,}" for k, v in card.get("steps", {}).items())
    classes = ", ".join(f"{l} {n:,}" for l, n in card.get("classes", {}).items())
    step4 = f"   ④ {card['step4']}\n" if card.get("step4") else ""
    return (f"Image set {card.get('name')} ({card.get('title', '')}) · {card.get('n_images', 0):,} images · built {card.get('created', '?')} by "
            f"deepgray {card.get('code', {}).get('deepgray', '?')} ({card.get('code', {}).get('variant', '?')})\n   {steps}\n{step4}   classes: {classes}\n"
            f"   fingerprint {str(card.get('index_sha256', ''))[:16]}…")
