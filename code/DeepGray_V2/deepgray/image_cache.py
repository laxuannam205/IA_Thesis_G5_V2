"""Steps ③ ④ · Image memory table: the 512 × 512 image of a file is built once, saved, and reused by every later run.

Before a file goes through ③ ④ (bytes → grayscale → PCA → resize), ImageStore asks this table whether the image of exactly this file content has
already been built with exactly this conversion:
  • yes → the saved PNG is read and used as is (③ ④ are skipped for that file);
  • no  → ③ ④ run as before, then the image is saved and one row is added to the table.

Key = SHA-256 of the file CONTENT, computed from the bytes read at lookup time (never the file name, never a hash copied from another table), together
with the conversion signature = PCA variance + image size + a fingerprint of the code that decides the pixels (grayscale.py; pca_keep_variance,
resize_square and image_from_bytes of pca.py; read_bytes of data.py). Another parameter or an edit of that code gives another signature = another,
empty table, so an image built another way is never reused. Only ORIGINAL images are stored, one per file content, independent of class, split and
run; the augmented images of ⑥ are never stored here.

The conversion is deterministic, so a reused image is the image a fresh conversion gives. Every run checks it: the first `verify` reused images are
also rebuilt from the bytes and compared with the saved ones. Identical, or different by at most ROUNDING grey level (rounding of the PCA
reconstruction on another CPU / numpy build), is accepted; a larger difference or another k means the table does not reproduce today's conversion:
the table is then set aside for the rest of the run (every image is rebuilt from the bytes and the table is rewritten).

Layout of the table (folder = the folder the table works in):
    <folder>/<signature>/index.csv                           the table: sha256, k (PCA directions kept), file_size, width, height (true grayscale size), created
    <folder>/<signature>/<first 2 hex digits>/<sha256>.png   the image: 8-bit, single channel, size × size
    <folder>/<signature>/info.json                           parameters, code fingerprint and library versions of the run that created the table

Two ways of keeping it (2026-12-05, after the Colab runs of 2026-12-04):
  • local machine: folder = Config.image_cache_dir, the loose files above, nothing else.
  • Colab: reading one small file from Drive costs about 0.6 s whatever its size (measured: 617 s per 1,000 saved images read back, against 239 s to convert
    1,000 files and save them), so the loose files are NOT kept on Drive. The table works on the local disk of the Colab machine (Config.image_cache_local) and
    Drive (Config.image_cache_dir) only holds PACKS, a few large files that are copied in one sequential read each:
        <Drive folder>/<signature>/packs/pack_<UTC time>_<first sha>_<n>.zip   n images <2 hex>/<sha256>.png (stored, not compressed) + rows.csv (their table rows)
        <Drive folder>/<signature>/info.json
    Opening the table copies every pack not yet on the local disk and unpacks it; the images built in the run are written to the local disk and sent to Drive
    as a new pack every `pack_every` new images and when the table is closed. A pack is written under a temporary name then renamed; an unreadable pack is
    skipped (its files are simply converted again). Only the members named by a valid row of rows.csv are unpacked, to the path the table itself computes.
"""
import datetime
import hashlib
import inspect
import json
import os
import pathlib
import re
import shutil
import sys
import time
import zipfile

import numpy as np
from PIL import Image

from . import grayscale, pca
from .data import read_bytes

INDEX_COLUMNS = ["sha256", "k", "file_size", "width", "height", "created"]
ROUNDING = 1          # verification: largest pixel difference still read as "the same image up to rounding"
FLUSH_EVERY = 50      # new rows written to index.csv are flushed to disk every this many rows (and when the table is closed)
REPORT_FILE = "image_cache.json"
PACK_FOLDER = "packs"     # sub-folder of <Drive folder>/<signature>/ holding the packs
PACK_ROWS = "rows.csv"    # member of a pack: the table rows of its images (same columns as index.csv)
PACK_EVERY = 2000         # a new pack is sent to Drive every this many new images (≈ 350 MB) and when the table is closed
_SHA = re.compile(r"[0-9a-f]{64}")


def conversion_fingerprint():
    """12 hex digits naming the code that decides the pixels of an image: grayscale.py (width table, byte → pixel), pca_keep_variance, resize_square
    and image_from_bytes of pca.py, read_bytes of data.py. Editing any of them (even a comment) changes the fingerprint, hence the table used."""
    source = "\n".join(inspect.getsource(x) for x in (grayscale, pca.pca_keep_variance, pca.resize_square, pca.image_from_bytes, read_bytes))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]


def sha256_bytes(b):
    """SHA-256 (hex) of a uint8 array = of the file content."""
    return hashlib.sha256(np.ascontiguousarray(b)).hexdigest()


def libraries():
    """Versions that can change the last bit of a PCA reconstruction or of a resize (recorded in info.json, shown when they differ)."""
    import PIL
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pillow": PIL.__version__}


class ImageCache:
    """The image memory table of one conversion signature. get(path) -> (image, k); report() / save_report() say what was reused and what was built."""

    def __init__(self, folder, variance=0.95, size=512, verify=10, remote=None, pack_every=PACK_EVERY):
        self.variance, self.size, self.verify = variance, size, int(verify or 0)
        self.fingerprint = conversion_fingerprint()
        self.signature = f"pca{variance:g}_{size}px_{self.fingerprint}"
        self.dir = pathlib.Path(folder) / self.signature
        self.dir.mkdir(parents=True, exist_ok=True)
        # remote = the Drive folder holding the packs (None: the table is only the loose files of `folder`, as on the local machine)
        self.remote = pathlib.Path(remote) / self.signature / PACK_FOLDER if remote else None
        self.pack_every = int(pack_every or 0)
        self.packs = {"loaded": 0, "images_loaded": 0, "unreadable": 0, "seconds_loading": 0.0, "written": 0, "images_written": 0, "not_sent": 0}
        self._packed = self._read_names("packed_sha.txt")                # contents already in a pack on Drive
        self._retry_at = 0                                               # after a pack could not be written: number of waiting images at which the next attempt is made
        self._created = {}
        if self.remote is not None:
            self._load_packs()
        self.index = self._read_index()
        self._unpacked = [s for s in self.index if s not in self._packed] if self.remote is not None else []   # on the local disk, not yet in a pack
        self.n_at_start = len(self.index)
        self.counts = {"reused": 0, "built": 0, "rebuilt": 0}            # per file content, by its FIRST request in this run: image read from the table | not in the table, built and added | in the table but built again
        self.repeats = 0                                                  # later requests of a content already asked in this run (an image not kept in RAM is asked again): not counted above
        self._asked = set()
        self.checked = {"identical": 0, "rounding": 0, "different": 0}   # verification of the first `verify` reused images
        self.trusted = True                                               # False after a failed verification: the table is not read any more in this run
        self._out, self._pending = None, 0
        self.info = self._read_or_write_info()

    # ------------------------------------------------ files of the table
    def _path(self, sha):
        return self.dir / sha[:2] / f"{sha}.png"

    def _read_index(self):
        """index.csv -> {sha256: {k, file_size, width, height}}. A later row of the same sha256 replaces an earlier one; a damaged row (a session that
        died while writing) is skipped: its file is simply converted again."""
        rows, path = {}, self.dir / "index.csv"
        if not path.is_file():
            return rows
        with open(path, encoding="utf-8", newline="") as f:
            header = f.readline().rstrip("\r\n").split(",")
            for line in f:
                cells = line.rstrip("\r\n").split(",")
                if len(cells) != len(header):
                    continue
                r = dict(zip(header, cells))
                try:
                    if len(r["sha256"]) == 64:
                        rows[r["sha256"]] = {c: int(r[c]) for c in ("k", "file_size", "width", "height")}
                except (KeyError, ValueError):
                    continue
        return rows

    def _read_or_write_info(self):
        path = (self.remote.parent if self.remote is not None else self.dir) / "info.json"     # with packs: next to them on Drive, so it survives the session
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            path = self.dir / "info.json"
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        info = {"signature": self.signature, "variance": self.variance, "image_size": self.size, "code_fingerprint": self.fingerprint,
                "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "libraries": libraries(),
                "key": "SHA-256 of the file content", "columns": INDEX_COLUMNS}
        path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        return info

    # ------------------------------------------------ packs on Drive (remote)
    def _read_names(self, name):
        path = self.dir / name
        return set(path.read_text(encoding="utf-8").split()) if path.is_file() else set()

    def _add_names(self, name, values):
        with open(self.dir / name, "a", encoding="utf-8", newline="") as f:
            f.write("".join(f"{v}\n" for v in values))

    def _append_rows(self, lines):
        """Adds complete rows to index.csv (header first when the file is new; a missing last line end is repaired first)."""
        path = self.dir / "index.csv"
        is_new = not path.is_file() or path.stat().st_size == 0
        ends_with_newline = True
        if not is_new:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                ends_with_newline = f.read(1) == b"\n"
        with open(path, "a", encoding="utf-8", newline="") as f:
            if is_new:
                f.write(",".join(INDEX_COLUMNS) + "\n")
            elif not ends_with_newline:
                f.write("\n")
            f.write("".join(line + "\n" for line in lines))

    def _unpack(self, zip_path):
        """Unpacks one pack into the local table. Only the members named by a valid row of rows.csv are written, each to the path the table computes from
        its SHA-256 (member names are never used as paths). A later pack replaces the image and row of an earlier one. Returns the number of images."""
        good, shas = [], []
        with zipfile.ZipFile(zip_path) as z:
            names = set(z.namelist())
            rows = z.read(PACK_ROWS).decode("utf-8").splitlines()
            if not rows or rows[0].split(",") != INDEX_COLUMNS:
                raise ValueError(f"{PACK_ROWS}: unexpected columns")
            for line in rows[1:]:
                cells = line.split(",")
                if len(cells) != len(INDEX_COLUMNS) or not _SHA.fullmatch(cells[0]) or not all(c.isdigit() for c in cells[1:5]):
                    continue
                sha = cells[0]
                member = f"{sha[:2]}/{sha}.png"
                if member not in names:
                    continue
                target = self._path(sha)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".tmp")
                with z.open(member) as src, open(tmp, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                os.replace(tmp, target)
                good.append(line)
                shas.append(sha)
        if good:
            self._append_rows(good)
            self._add_names("packed_sha.txt", shas)
            self._packed.update(shas)
        return len(good)

    def _load_packs(self):
        """Copies every pack of the Drive folder not yet unpacked on this machine (one sequential read per pack) and unpacks it into the local table."""
        t0 = time.time()
        done = self._read_names("packs_loaded.txt")
        try:
            packs = sorted(self.remote.glob("pack_*.zip")) if self.remote.is_dir() else []
        except OSError as e:
            print(f"⚠ Image memory table: the packs in {self.remote} cannot be listed ({type(e).__name__}: {e}); this run builds the images it needs", flush=True)
            packs = []
        todo = [q for q in packs if q.name not in done]
        if todo:
            print(f"Image memory table: copying {len(todo)} pack(s) from {self.remote} to {self.dir} …", flush=True)
        tmp = self.dir / "_pack_download.tmp"
        for q in todo:
            try:
                shutil.copyfile(q, tmp)
                n = self._unpack(tmp)
            except (OSError, zipfile.BadZipFile, ValueError, KeyError, EOFError) as e:
                self.packs["unreadable"] += 1
                print(f"⚠ Image memory table: pack {q.name} cannot be read ({type(e).__name__}); it is skipped, its files are converted again when needed", flush=True)
                continue
            finally:
                tmp.unlink(missing_ok=True)
            self._add_names("packs_loaded.txt", [q.name])
            self.packs["loaded"] += 1
            self.packs["images_loaded"] += n
        self.packs["seconds_loading"] = round(time.time() - t0, 1)
        if todo:
            print(f"Image memory table: {self.packs['loaded']} pack(s), {self.packs['images_loaded']:,} images unpacked · {self.packs['seconds_loading']:.0f} s", flush=True)

    def write_pack(self):
        """Sends the images built since the last pack to Drive as ONE new pack. Returns its name, or None when there is nothing to send / no Drive folder /
        the copy failed (the images stay in the local table and are sent by the next call)."""
        if self.remote is None or not self._unpacked:
            return None
        t0 = time.time()
        self.flush()
        shas = list(dict.fromkeys(self._unpacked))
        tmp = self.dir / "_pack_upload.tmp"
        lines, sent = [",".join(INDEX_COLUMNS)], []
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:           # PNG is already compressed: stored as is
            for sha in shas:
                row, png = self.index.get(sha), self._path(sha)
                if row is None or not png.is_file():
                    continue
                z.write(png, f"{sha[:2]}/{sha}.png")
                lines.append(f"{sha},{row['k']},{row['file_size']},{row['width']},{row['height']},{self._created.get(sha, '')}")
                sent.append(sha)
            z.writestr(PACK_ROWS, "\n".join(lines) + "\n")
        if not sent:
            tmp.unlink(missing_ok=True)
            self._unpacked = []
            return None
        name = f"pack_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%S}_{sent[0][:8]}_{len(sent)}.zip"
        n_bytes = tmp.stat().st_size
        try:
            self.remote.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp, self.remote / (name + ".tmp"))
            os.replace(self.remote / (name + ".tmp"), self.remote / name)
        except OSError as e:
            self.packs["not_sent"] += 1
            self._retry_at = len(self._unpacked) + self.pack_every       # not again at every new image: the next attempt waits for pack_every more images (or close())
            print(f"⚠ Image memory table: the pack of {len(sent):,} new images could not be written to {self.remote} ({type(e).__name__}: {e}); "
                  f"the images stay on the local disk and are sent with the next pack", flush=True)
            return None
        finally:
            tmp.unlink(missing_ok=True)
        self._add_names("packs_loaded.txt", [name])
        self._add_names("packed_sha.txt", sent)
        self._packed.update(sent)
        self._unpacked = []
        self._retry_at = 0
        self.packs["written"] += 1
        self.packs["images_written"] += len(sent)
        print(f"Image memory table: pack {name} written to Drive ({len(sent):,} new images, {n_bytes / 2**20:.0f} MB) · {time.time() - t0:.0f} s", flush=True)
        return name

    def _read_image(self, sha):
        """The saved image of sha, or None when the PNG is missing, unreadable or not a size × size single-channel image (the file is then converted again)."""
        try:
            with Image.open(self._path(sha)) as im:
                if im.mode != "L" or im.size != (self.size, self.size):
                    return None
                return np.array(im, dtype=np.uint8)
        except Exception:                                    # any reading error of a damaged PNG: fall back to the conversion from the bytes
            return None

    def _store(self, sha, image, k, n_bytes):
        """Saves the image and adds its row. The PNG is written under a temporary name then renamed, so a session that dies never leaves half an image
        under the final name."""
        p = self._path(sha)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        Image.fromarray(np.asarray(image, np.uint8)).save(tmp, format="PNG")
        os.replace(tmp, p)
        W, H = grayscale.image_shape(n_bytes)
        row = {"k": int(k), "file_size": int(n_bytes), "width": int(W), "height": int(H)}
        self.index[sha] = row
        if self._out is None:
            path = self.dir / "index.csv"
            is_new = not path.is_file() or path.stat().st_size == 0
            ends_with_newline = True
            if not is_new:
                with open(path, "rb") as f:                  # a session that died while writing can leave a last line without its line end
                    f.seek(-1, os.SEEK_END)
                    ends_with_newline = f.read(1) == b"\n"
            self._out = open(path, "a", encoding="utf-8", newline="")
            if is_new:
                self._out.write(",".join(INDEX_COLUMNS) + "\n")
            elif not ends_with_newline:
                self._out.write("\n")
        created = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        self._out.write(f"{sha},{row['k']},{row['file_size']},{row['width']},{row['height']},{created}\n")
        self._pending += 1
        if self._pending >= FLUSH_EVERY:
            self.flush()
        if self.remote is not None:                          # queue for the next pack sent to Drive
            self._created[sha] = created
            self._unpacked.append(sha)
            if self.pack_every and len(self._unpacked) >= max(self.pack_every, self._retry_at):
                self.write_pack()

    def flush(self):
        if self._out is not None:
            self._out.flush()
            try:
                os.fsync(self._out.fileno())
            except OSError:
                pass
        self._pending = 0

    def close(self):
        """Writes the pending rows of index.csv to disk and sends the images not yet in a pack to Drive (the table stays usable: a later get() opens the
        file again)."""
        if self._out is not None:
            self.flush()
            self._out.close()
            self._out = None
        self.write_pack()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------ the lookup
    def _count(self, sha, outcome):
        """A file content counts once per run, by what happened the first time it was asked; a later request of the same content is a repeat."""
        if sha in self._asked:
            self.repeats += 1
        else:
            self._asked.add(sha)
            self.counts[outcome] += 1

    def get(self, path):
        """(image, k) of the file at `path`: read from the table when exactly this content was converted before, otherwise built (③ ④), saved and added."""
        b = read_bytes(path)
        sha = sha256_bytes(b)
        known = sha in self.index
        row = self.index[sha] if known and self.trusted else None
        saved = self._read_image(sha) if row is not None else None
        if saved is not None and sum(self.checked.values()) >= self.verify:
            self._count(sha, "reused")
            return saved, row["k"]
        image, k = pca.image_from_bytes(b, self.variance, self.size)
        if saved is not None:                                # verification: this reused image was also rebuilt, compare the two
            diff = int(np.abs(image.astype(np.int16) - saved).max())
            if k == row["k"] and diff <= ROUNDING:
                self.checked["identical" if diff == 0 else "rounding"] += 1
                self._count(sha, "reused")
                return saved, row["k"]
            self.checked["different"] += 1
            self.trusted = False
            print(f"⚠ Image memory table {self.dir}: the saved image of {sha[:16]}… differs from the image built now from the same bytes "
                  f"(largest pixel difference {diff}; k saved {row['k']}, now {k}). The table is NOT used in this run: every image is rebuilt "
                  f"from the bytes and the table is rewritten.", flush=True)
        self._store(sha, image, k, len(b))
        self._count(sha, "rebuilt" if known else "built")
        return image, k

    # ------------------------------------------------ what happened in this run
    def summary(self):
        return {"folder": str(self.dir), "packs_folder": str(self.remote) if self.remote is not None else None, "packs": dict(self.packs), "signature": self.signature, "variance": self.variance, "image_size": self.size,
                "code_fingerprint": self.fingerprint, "images_at_start": self.n_at_start, "images_now": len(self.index),
                "files_asked": sum(self.counts.values()), **self.counts, "repeat_requests": self.repeats, "verify": self.verify, "verification": dict(self.checked),
                "table_used": self.trusted, "libraries_now": libraries(), "libraries_of_the_table": self.info.get("libraries")}

    def report(self):
        """Text for the notebook: how many images came from the table, how many were built, and the result of the verification."""
        c, v = self.counts, self.checked
        lines = [f"Image memory table {self.dir}: {self.n_at_start:,} images at the start of this run, {len(self.index):,} now.",
                 f"  {sum(c.values()):,} files asked for their image: {c['reused']:,} reused from the table (③ ④ skipped) · {c['built']:,} not in the table: "
                 f"built (③ ④) and added · {c['rebuilt']:,} in the table but built again (saved image missing or unreadable, or table set aside)."
                 + (f" {self.repeats:,} of these files were asked a second time in this run (image not kept in RAM) and then read from the table." if self.repeats else "")]
        if self.remote is not None:
            k = self.packs
            lines.append(f"  Packs on Drive ({self.remote}): {k['loaded']} copied and unpacked at the start ({k['images_loaded']:,} images, {k['seconds_loading']:.0f} s)"
                         + (f", {k['unreadable']} unreadable and skipped" if k["unreadable"] else "")
                         + f" · {k['written']} written in this run ({k['images_written']:,} new images)"
                         + (f" · {len(self._unpacked):,} new images not sent yet (sent when the table is closed)" if self._unpacked else "")
                         + (f" · ⚠ {k['not_sent']} pack(s) could not be written" if k["not_sent"] else ""))
        if sum(v.values()):
            lines.append(f"  Verification: {sum(v.values())} reused images were also rebuilt from the bytes and compared with the saved ones: "
                         f"{v['identical']} identical, {v['rounding']} within {ROUNDING} grey level (rounding), {v['different']} different"
                         + (" → the table was set aside for this run." if v["different"] else "."))
        elif self.verify:
            lines.append("  Verification: no image was reused in this run, so there was nothing to compare.")
        return "\n".join(lines)

    def save_report(self, results_dir):
        """<results_dir>/image_cache.json: the summary of this run (which table, how many images reused / built, verification)."""
        out = pathlib.Path(results_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / REPORT_FILE).write_text(json.dumps(self.summary(), ensure_ascii=False, indent=1), encoding="utf-8")
        return REPORT_FILE


def open_cache(cfg):
    """The image memory table named by cfg.image_cache_dir, or None when it is off (None: every image is built from the bytes, as before)."""
    if not getattr(cfg, "image_cache_dir", None):
        print("Image memory table: off (Config.image_cache_dir = None): the image of every file is built from its bytes", flush=True)
        return None
    local = getattr(cfg, "image_cache_local", None)          # Colab: the table works on the local disk, Drive (image_cache_dir) holds the packs
    cache = (ImageCache(local, cfg.variance, cfg.image_size, cfg.image_cache_verify, remote=cfg.image_cache_dir) if local
             else ImageCache(cfg.image_cache_dir, cfg.variance, cfg.image_size, cfg.image_cache_verify))
    print(f"Image memory table: {cache.dir}" + (f" (working copy on the local disk; packs on Drive in {cache.remote})" if cache.remote is not None else "")
          + f" · {cache.n_at_start:,} images saved by earlier runs · a file whose image is there skips ③ ④, "
          f"the others are built and added (key: SHA-256 of the file content)", flush=True)
    if cache.remote is not None and (cache.remote.parent / "index.csv").is_file():
        print(f"  note: {cache.remote.parent} also holds loose images written by the first build of the table (2026-12-05, one file per image). They are not read "
              f"any more (reading them one by one from Drive is slower than converting the files); that index.csv and its two-character sub-folders can be deleted.", flush=True)
    then, now = cache.info.get("libraries"), libraries()
    if then and then != now:
        print(f"  the table was created with {then}; this run uses {now}: the verification below tells whether the saved images still equal a fresh conversion", flush=True)
    return cache
