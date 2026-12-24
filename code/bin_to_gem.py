#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: bin_to_gem.py  (v1.4)

v1.4 (2026-12-13), two options; with --glcm-norm minmax and --channels RGB
the images are identical to v1.3:
  --glcm-norm log (NEW DEFAULT) | minmax
      B = log(1 + count) before the global min-max. With raw counts (v1.3)
      the largest cell, usually the (0, 0) pair of zero-byte runs, sets the
      scale and the other cells end near 0: measured on 200 random BODMAS
      files, median 1.4% of the B pixels >= 1/255 and mean value 0.0006
      ("black" channel); with log(1 + count) 94.3% and 0.151. The order of
      the counts is kept (log is monotonic). Not in the paper: see [C] in B.
  --channels RGB (default) | R | G | B
      R, G or B writes only that channel (Markov, entropy graph or GLCM) as a
      1-channel grayscale PNG (16-bit by default), to train on one channel at
      a time. Only the selected channel is computed. RGB = the GEM image.

Converts deduplicated, disarmed .bin files into 3-channel 256x256 GEM images
(.png, 16 bits per channel) following Conti, Khandhar & Vinod (2022),
"A few-shot malware classification approach for unknown family recognition
using malware feature visualization", Computers & Security 122, 102887
(Sections 3.2 - 3.3).

Channel order (Sec. 3.3: a 3x256x256 array holding Markov, Entropy graph and
Gray-level matrix, in that order):
  R = Markov image        (Sec. 3.2.1, after Yuan et al., 2020)
  G = Entropy graph image (Sec. 3.2.2, after Han et al., 2015)
  B = Gray-level matrix   (Sec. 3.2.3, GLCM arranged as an image)

======================= COMPARISON WITH THE PAPER =======================
Legend:
  [A] follows the paper's text / equations / figures
  [B] NOT specified (or self-contradictory) in the paper -> choice made
      here + reason
  [C] deliberately different from the paper + reason
The authors did not publish code, so no [B] item can be verified exactly.
Every [B] and [C] choice is fixed in code and recorded in gem_config.json.

R  Markov image (Sec. 3.2.1, Eq. 1-2, Fig. 2-3)
  [A] 256x256 matrix initialised to 0; a 2-byte sliding window with step 1
      over the WHOLE byte stream; first byte of the bigram = row, second =
      column; +1 per bigram (byte frequency table BFT). Running the example
      of Fig. 2 reproduces the BFT shown there.
  [A] Eq. 1: BPT_ij = BFT_ij / S_i (S_i = sum of row i), 0 if S_i = 0.
  [B] Eq. 2 as printed mixes the two tables:
          MI_ij = (BPT_ij - min(BFT[i])) / (max(BFT[i]) - min(BFT[i]))
      Taken literally it is meaningless (a probability minus a count; for
      real files every value is <= 1/S_i ~ 0, and negative whenever
      min(BFT[i]) > 0), so it is treated as a typo.
      Choice: ROW-WISE min-max on a single table. Applying it to BPT or to
      BFT gives the same result (BPT = BFT / S_i, and min-max is invariant
      to multiplication by a positive constant), so there is no need to
      guess which table the authors meant.
      !! The paper contradicts itself here: Fig. 2 colours the Markov image
      with the raw BPT values (row 0x00 = 0.66 / 0.33), i.e. WITHOUT
      row-wise stretching; under Eq. 2 that row would be 1 / 0.5. Eq. 2 is
      followed because (1) it is the only formal definition and carries an
      explicit row index [i]; (2) the real GEM images of packed samples in
      Fig. 19 (b, c, e, f) have a yellowish background, i.e. a large R
      channel over a wide area, which only happens with row-wise stretching
      (random data: mean ~0.39, whereas raw BPT is only ~1/256 = 0.004 and
      would be invisible); (3) Fig. 2 is a hand-drawn illustration. Point
      (2) is read off the PDF figures and is an inference, not proof.
  [B] Rows with max = min (including all-zero rows): Eq. 2 becomes 0/0 and
      the paper is silent -> set to 0.
  [B] No padding for the Markov image: the paper only mentions padding for
      the entropy graph (Sec. 3.2.2).

G  Entropy graph image (Sec. 3.2.2, Eq. 3, Fig. 4-5, 8, 19)
  [A] 128-byte blocks; zero-padded to a multiple of 128; Shannon entropy of
      each block (Eq. 3); line plot, x = block index, y = entropy; image
      256x256.
  [A] Fixed y-axis 0..8: Fig. 4 has the 0 tick exactly on the bottom edge
      and 8 exactly on the top edge of the frame; in Fig. 19 the line of
      the UPX sample sits at ~81% of the frame height = 6.55 / 8 (a random
      128-byte block has an entropy of ~6.55 bits).
  [A] White background, black line (Fig. 5, 8) -> in the GEM image the G
      channel is almost entirely at its maximum (green background) and the
      line is 0.
  [B] Log base: Eq. 3 only writes "log". log2 is used because Fig. 4 shows
      5.1890 > ln(128) = 4.85 (impossible for ln), and the 0..8 axis is a
      bit scale.
  [B] Plot layout: the paper only says "plotted on a graph ... resized to
      256x256". Fig. 5, 8 and 19 show a matplotlib figure with the DEFAULT
      layout: an axes frame, no ticks / labels, the frame occupying
      left=0.125, right=0.9, bottom=0.11, top=0.88 of the image (measured
      on Fig. 19: 0.125 / 0.90 / 0.107 / 0.878), the curve 5% inside the
      frame along x (default axes.xmargin; measured 0.049), no margin along
      y (a line dropping to 0 touches the bottom edge exactly).
      -> that layout is reproduced. Consequence: the entropy line only uses
      a ~180 x 197 pixel area in the middle of the image.
  [C] matplotlib is NOT used; the plot is rasterised directly at 256x256.
      Reason: the paper gives no figsize, dpi, line width, anti-aliasing or
      resize interpolation, so no method can match it pixel for pixel; an
      own rasteriser is deterministic and independent of library versions.
      Remaining difference from the paper's images: the frame and the line
      here are exactly 1 pixel wide and binary (0 / max); the paper's images
      have intermediate grey levels from anti-aliasing and resizing.
      Drawing: block k is placed at x_k according to the layout above; the
      points are joined into a polyline; each pixel column is filled over
      the full range of the line inside that column (files with more than
      ~180 blocks: several blocks per column).
  [C] Single-block files (<= 128 bytes): matplotlib draws nothing (one
      point is not a line); here one pixel is drawn in the middle of the
      x-axis so that the information is not lost.

B  Gray-level matrix image (Sec. 3.2.3, Fig. 6-7)
  [A] Grayscale image -> reduce 256 to 128 levels -> GLCM with distance 1,
      angles 0, 45, 90, 135 degrees (128x128x1x4) -> split into four
      128x128 matrices, arranged as 256x256 following Fig. 6:
      [[0deg, 45deg], [90deg, 135deg]] -> normalised to 0..1.
  [B] Grayscale image width: the paper only says "convert each malware
      binary to a grayscale image". The Nataraj width table is used (the
      paper cites Nataraj et al. 2011 for grayscale images; identical to
      bin_to_grayscale.py), last row zero-padded. This choice affects the
      45, 90 and 135 degree matrices (pixel pairs on different rows), and
      the 0 degree matrix only through pairs wrapping at a row end.
  [B] Level reduction: not specified. q = b >> 1 (merges each pair of
      adjacent levels).
  [B] GLCM details: the paper's 128x128x1x4 shape is exactly the output of
      skimage.feature.graycomatrix -> that function's defaults are used:
      symmetric=False, normed=False (raw counts), offsets (row, col):
      0deg=(0,+1), 45deg=(+1,+1), 90deg=(+1,0), 135deg=(+1,-1).
      --self-test compares against skimage when it is installed.
  [B] Normalisation: the paper only says "normalized between 0 and 1".
      Global min-max over the 256x256 image (one common scale for all four
      angles).
  [C] v1.4 default --glcm-norm log: log(1 + count) BEFORE that min-max
      (--glcm-norm minmax = v1.3 = raw counts). Reason: with raw counts one
      cell dominates and the channel is nearly black (see v1.4 above). This
      transform is NOT in the paper.

Channel stacking and storage (Sec. 3.3, Fig. 8)
  [A] A 3x256x256 array filled in the order Markov, Entropy graph,
      Gray-level matrix -> R, G, B. Matches Fig. 8 (green background =
      entropy graph in the G channel).
  [B] The name "GEM" lists the channels in reverse (Gray-level, Entropy,
      Markov). The array description of Sec. 3.3 is followed; if the
      authors actually used the order of the name, R and B are swapped
      (indistinguishable from the figures) and G is unchanged.
  [C] Storage format: the paper feeds real values in 0-1 straight into
      the CNN and does not mention files. At 8 bits, GLCM / Markov cells
      smaller than 1/510 of the maximum round to 0 (measured on real files:
      >90% of the non-zero GLCM cells are lost). Hence 16-bit PNG per
      channel is the DEFAULT (--bits 16): value = floor(v * 65535 + 0.5).
      Reading with TensorFlow:
        x = tf.io.decode_png(tf.io.read_file(path), channels=3, dtype=tf.uint16)
        x = tf.cast(x, tf.float32) / 65535.0   # -> 0-1 as in the paper
        (or / 257.0 -> 0-255 scale for EfficientNetV2)
      (Do NOT use decode_image / image_dataset_from_directory with default
      settings: they reduce to 8 bits.) --bits 8 is compatible with 8-bit
      image loaders but loses information. The log records the fraction of
      non-zero cells before / after quantisation (*_nz_float / *_nz_out).
  [C] Header restoration: not part of the paper (the paper works on the
      original files). See "Input" below.
==========================================================================

Input
  <class>/<name>.bin written by disarm_only.py (directly, or as symlinks
  created by dedup.py --export-only). disarm_only.py keeps only files whose
  first 2 bytes are 4D 5A ("MZ"), overwrites them with 00 00 so the files
  cannot be executed, keeps the original file name (only the extension
  becomes .bin) and writes disarmed_manifest.csv (class_label,
  original_filename, disarmed_filename, orig_first_2bytes_hex,
  file_size_bytes).
  Before computing the three channels the first 2 bytes are restored in
  memory (the file on disk is never modified), so the image is built from
  exactly the bytes of the file that was disarmed. Source of the 2 bytes,
  in order of priority:
    1. a "_XXXX" hex suffix in the file name (legacy <id>_4D5A.bin names);
    2. --missing-header keep: nothing is restored;
    3. the entry for the file in disarmed_manifest.csv (orig_first_2bytes_hex);
    4. --missing-header default: 4D 5A (error: refuse the file).

Integrity checks
  - disarmed_manifest.csv (when found, see --manifest): the file must have
    exactly file_size_bytes bytes and its first 2 bytes must still be
    00 00. Otherwise the file is not the one disarm_only.py wrote, no image
    is created and the sample is counted as an error. Files without an
    entry are converted and reported (manifest_match = missing).
  - SHA-256: if the file name is a 64-hex hash, the SHA-256 of the restored
    bytes is compared with it and logged (sha_match). A mismatch NEVER
    prevents the image: it is expected when the name is the hash of the
    original binary and the publisher modified the file before release
    (e.g. BODMAS distributes "disarmed" malware under the hash of the
    original sample).

Every channel uses only the bytes of the file itself, fixed scales, no
labels and no dataset-wide statistics -> safe to run BEFORE the
train/val/test split.

Output in the -o directory:
  <class>/<sample_id>.png
  gem_log.csv           : one row per sample (+ block count, per-channel checks)
  gem_summary.{txt,csv} : per-class summary
  gem_config.json       : parameters + library versions (reproducibility)
  gem_preview.png       : (optional --preview K) K images per class, split
                          into channels

Data safety:
  - .png files are never deleted; --overwrite only rewrites the images of
    the current jobs (atomically).
  - Refuses an -o directory that already contains .png files or another
    *_config.json but no gem_config.json.
  - The log is written row by row; after an interruption a rerun reuses the
    finished results.
  - An interrupted --overwrite run that changed parameters is flagged in
    gem_config.json; the next run must use --overwrite again, so old and
    new images are never mixed.
  - Memory: processed in chunks; peak RAM ~1 byte per file byte + a fixed
    part.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import sys
import time
import zlib

import numpy as np
import PIL
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

HEX4 = re.compile(r"^[0-9A-Fa-f]{4}$")
HEX64 = re.compile(r"^[0-9A-Fa-f]{64}$")

GEM_SIZE = 256
CHANNEL_ORDER = "R=markov, G=entropy_graph, B=gray_level_matrix"

# --- Markov ---
MARKOV_CHUNK = 1 << 22            # byte pairs per chunk (~16 MB temporary)
MARKOV_NORM = ("row-wise min-max of bigram counts (= of row probabilities);"
               " row with max==min -> 0")

# --- Entropy graph ---
ENT_BLOCK = 128
ENT_HMAX = math.log2(ENT_BLOCK)   # 7.0 bits: max entropy of a 128-byte block
ENT_YLIM = 8.0                    # paper's y-axis: 0..8 (Fig. 4, Fig. 19)
ENT_BLOCK_CHUNK = 1 << 13         # blocks per chunk (~30 MB temporary)
# Default matplotlib layout (figure.subplot.left/right/bottom/top and
# axes.xmargin), inferred from the axes frame visible in Figs. 5, 8, 19.
ENT_AX_LEFT, ENT_AX_RIGHT = 0.125, 0.9
ENT_AX_BOTTOM, ENT_AX_TOP = 0.11, 0.88
ENT_XMARGIN = 0.05
ENT_DESC = ("blocks of 128 B, zero-padded to a multiple of 128; Shannon"
            " entropy log2; y-axis fixed [0, 8] (paper Fig. 4)")
ENT_RENDER = ("own rasterizer reproducing the default matplotlib layout seen"
              " in the paper's Figs. 5/8/19: axes frame at left=0.125,"
              " right=0.9, bottom=0.11, top=0.88, no ticks; x margin 5%, no y"
              " margin; polyline, each pixel column filled over the curve's"
              " range in that column; 1-px binary frame and line;"
              " background=max, ink=0; nb=1 -> single pixel")

# --- Gray-level matrix ---
GLCM_LEVELS = 128
GLCM_QUANT = "q = b >> 1 (256 -> 128 levels)"
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))  # 0, 45, 90, 135 degrees
GLCM_DESC = ("distance 1, non-symmetric, raw counts; offsets (row,col):"
             " 0deg=(0,+1), 45deg=(+1,+1), 90deg=(+1,0), 135deg=(+1,-1)"
             " (= skimage graycomatrix 0.26, symmetric=False)")
GLCM_LAYOUT = "[[0deg, 45deg], [90deg, 135deg]] -> 256x256"
GLCM_NORMS = {                     # v1.4: --glcm-norm
    "log": "log(1 + count), then global min-max over the 256x256 image",
    "minmax": "global min-max over the 256x256 image (raw counts, v1.3)",
}
GLCM_NORM_NOTES = {
    "log": "GLCM: 'normalized between 0 and 1' implemented as log(1 + count)"
           " followed by a global min-max over the stacked 256x256 image."
           " The log is NOT in the paper (v1.4): with raw counts one cell"
           " (usually the zero-byte pair) dominates and the channel is nearly"
           " black.",
    "minmax": "GLCM: 'normalized between 0 and 1' implemented as global"
              " min-max over the stacked 256x256 image.",
}
CHANNEL_SETS = {"RGB": (0, 1, 2), "R": (0,), "G": (1,), "B": (2,)}   # v1.4: --channels
CHANNEL_NAMES = {0: "markov", 1: "entropy_graph", 2: "gray_level_matrix"}
GLCM_PIXELS_PER_CHUNK = 1 << 22   # pixels per row chunk (~16 MB temporary)

# --- Disarm manifest (written by disarm_only.py) ---
MANIFEST_NAME = "disarmed_manifest.csv"
MANIFEST_COLS = ("class_label", "disarmed_filename", "orig_first_2bytes_hex",
                 "file_size_bytes")
DISARMED_HEADER = "0000"

# Summary of the points the paper leaves open / where this script deviates
# (details: module docstring). Written verbatim to gem_config.json so that
# anyone using the images can see them.
PAPER_NOTES = [
    "Markov: Eq. 2 of the paper mixes BPT and BFT (typo); implemented as"
    " row-wise min-max (same result on either table). Fig. 2 of the paper"
    " instead shows raw BPT values - the paper is self-contradictory here.",
    "Markov: rows with max==min set to 0; no padding (both unspecified).",
    "Entropy: log base unspecified in Eq. 3; log2 used (Fig. 4 values exceed"
    " ln(128)); y-axis 0..8 as in Fig. 4.",
    "Entropy graph: layout (axes frame, margins, no ticks) inferred from"
    " Figs. 5/8/19 = matplotlib defaults; rendered by an own deterministic"
    " rasterizer instead of matplotlib because figsize, dpi, line width,"
    " anti-aliasing and resize interpolation are not given. Frame and line"
    " are 1-px binary, not anti-aliased as in the paper's images.",
    "GLCM: grayscale image width unspecified; Nataraj width table used,"
    " last row zero-padded.",
    "GLCM: 256->128 level reduction method unspecified; q = b >> 1.",
    "GLCM: symmetric/normed/angle convention unspecified; skimage"
    " graycomatrix defaults used (the paper's 128x128x1x4 shape matches"
    " that function).",
    "Channel order follows Sec. 3.3 (Markov, Entropy, Gray-level) = R, G, B;"
    " the name GEM lists them in reverse, so R/B could be swapped in the"
    " authors' code.",
    "Storage: the paper feeds 0-1 floats to the CNN and does not specify a"
    " file format; PNG 16-bit/channel by default to avoid 8-bit rounding.",
    "Input: the first 2 bytes (zeroed by disarm_only.py) are restored in"
    " memory from disarmed_manifest.csv (default 4D5A) before conversion;"
    " not part of the paper. Images are built from the files as"
    " distributed; for BODMAS malware these are the publisher's disarmed"
    " binaries, not the original samples.",
]


def channels_desc(channels: str) -> str:
  """v1.4: which channels the images hold."""
  if channels == "RGB":
    return "RGB = GEM image (3 channels)"
  return (f"{channels} only = {CHANNEL_NAMES[CHANNEL_SETS[channels][0]]},"
          " 1-channel grayscale PNG")


def paper_notes(cfg) -> list:
  """PAPER_NOTES + the notes that depend on the options (v1.4)."""
  notes = PAPER_NOTES + [GLCM_NORM_NOTES[cfg.get("glcm_norm_mode", "minmax")]]
  if cfg.get("channels", "RGB") != "RGB":
    notes.append("Channels: only " + channels_desc(cfg["channels"]) + "; one"
                 " channel of the GEM image, NOT the 3-channel image of the"
                 " paper (for training on one channel at a time).")
  return notes


def quant_desc(bits: int) -> str:
  return f"out = floor(v * {(1 << bits) - 1} + 0.5), v in [0, 1]; PNG {bits}-bit"


CONVERSION_KEYS = (
    "size",
    "channel_order",
    "missing_header",
    "markov_norm",
    "entropy",
    "entropy_render",
    "glcm_width_mode",
    "glcm_quant",
    "glcm",
    "glcm_layout",
    "glcm_norm",
    "channels",
    "bits",
    "quantization",
)

LOG_FIELDS = [
    "class_label",
    "sample_id",
    "src_rel",
    "out_rel",
    "file_size",
    "width",
    "height",
    "pad_bytes",
    "header_orig",
    "header_set",
    "header_src",
    "manifest_match",
    "sha256_restored",
    "sha_match",
    "markov_rows_used",
    "markov_nz_float",
    "markov_nz_out",
    "n_blocks",
    "entropy_block_mean",
    "glcm_top_cell_share",
    "glcm_nz_float",
    "glcm_nz_out",
    "verify",
    "status",
    "error",
]


# ===================================================================== #
#                           GEM computations                             #
# ===================================================================== #
def get_nataraj_width(num_bytes: int) -> int:
  """Table 1 of Nataraj et al. (2011). 1 kB = 1024 bytes.

  Same as bin_to_grayscale.py: exactly 10 kB -> 64, exactly 1000 kB -> 768
  (the paper writes "<10 kB" and ">1000 kB"); interior boundaries belong to
  the upper range.
  """
  kb = num_bytes / 1024.0
  if kb < 10:
    return 32
  elif kb < 30:
    return 64
  elif kb < 60:
    return 128
  elif kb < 100:
    return 256
  elif kb < 200:
    return 384
  elif kb < 500:
    return 512
  elif kb <= 1000:
    return 768
  else:
    return 1024


def quantize(v: np.ndarray, bits: int) -> np.ndarray:
  top = (1 << bits) - 1
  q = np.floor(np.clip(v, 0.0, 1.0) * top + 0.5)
  return q.astype(np.uint16 if bits == 16 else np.uint8)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
  return (struct.pack(">I", len(data)) + tag + data
          + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png16(path, arr: np.ndarray):
  """Write a 16-bit-per-channel RGB PNG (Pillow cannot write this type), or a
  16-bit grayscale PNG when arr has 1 channel (v1.4, --channels R/G/B)."""
  h, w, c = arr.shape
  assert c in (1, 3) and arr.dtype == np.uint16
  rows = arr.astype(">u2").reshape(h, w * c).view(np.uint8).reshape(h, w * 2 * c)
  raw = np.concatenate([np.zeros((h, 1), np.uint8), rows], axis=1)  # filter 0
  ihdr = struct.pack(">IIBBBBB", w, h, 16, 2 if c == 3 else 0, 0, 0, 0)
  with open(path, "wb") as f:
    f.write(b"\x89PNG\r\n\x1a\n")
    f.write(_png_chunk(b"IHDR", ihdr))
    f.write(_png_chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)))
    f.write(_png_chunk(b"IEND", b""))


def read_png16(path) -> np.ndarray:
  """Read back a 16-bit RGB or grayscale PNG written by write_png16 (filter 0
  only) -> (h, w, 3) or (h, w, 1) uint16."""
  data = Path(path).read_bytes()
  if data[:8] != b"\x89PNG\r\n\x1a\n":
    raise ValueError("not a PNG file")
  pos, idat = 8, []
  w = h = c = None
  while pos < len(data):
    ln = struct.unpack(">I", data[pos:pos + 4])[0]
    tag = data[pos + 4:pos + 8]
    body = data[pos + 8:pos + 8 + ln]
    if tag == b"IHDR":
      w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
      if depth != 16 or ctype not in (0, 2):
        raise ValueError(f"PNG is not 16-bit RGB / gray ({depth}, {ctype})")
      c = 3 if ctype == 2 else 1
    elif tag == b"IDAT":
      idat.append(body)
    pos += 12 + ln
  raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8)
  raw = raw.reshape(h, 1 + w * 2 * c)
  if raw[:, 0].any():
    raise ValueError("PNG uses a filter other than 0")
  return raw[:, 1:].copy().view(">u2").reshape(h, w, c).astype(np.uint16)


# ---------------------------- R: Markov ------------------------------- #
def markov_counts(x: np.ndarray, chunk: int = MARKOV_CHUNK) -> np.ndarray:
  """256x256 matrix of the number of (b_i, b_{i+1}) pairs. Chunked."""
  n = int(x.size)
  counts = np.zeros(256 * 256, dtype=np.int64)
  for a in range(0, max(n - 1, 0), chunk):
    b = min(a + chunk, n - 1)
    keys = x[a:b].astype(np.int32) * 256 + x[a + 1:b + 1]
    counts += np.bincount(keys, minlength=256 * 256)
  return counts.reshape(256, 256)


def markov_image(counts: np.ndarray) -> np.ndarray:
  """Row-wise min-max -> [0, 1]. Rows with max == min -> 0."""
  c = counts.astype(np.float64)
  lo = c.min(axis=1, keepdims=True)
  rng = c.max(axis=1, keepdims=True) - lo
  out = np.zeros_like(c)
  np.divide(c - lo, rng, out=out, where=rng > 0)
  return out


# ------------------------- G: Entropy graph --------------------------- #
_XLOG2X = np.zeros(ENT_BLOCK + 1, dtype=np.float64)
_XLOG2X[1:] = np.arange(1, ENT_BLOCK + 1) * np.log2(np.arange(1, ENT_BLOCK + 1))


def _entropy_rows(blk: np.ndarray) -> np.ndarray:
  """Entropy (bits) of each 128-byte row of a (k, 128) array."""
  k = blk.shape[0]
  keys = (np.arange(k, dtype=np.int64)[:, None] * 256 + blk).ravel()
  cnt = np.bincount(keys, minlength=k * 256).reshape(k, 256)
  return ENT_HMAX - _XLOG2X[cnt].sum(axis=1) / ENT_BLOCK


def block_entropies(x: np.ndarray, chunk: int = ENT_BLOCK_CHUNK) -> np.ndarray:
  """Entropy (bits, [0, 7]) of each 128-byte block; last block zero-padded."""
  n = int(x.size)
  nb = max(1, math.ceil(n / ENT_BLOCK))
  full = n // ENT_BLOCK
  out = np.empty(nb, dtype=np.float64)
  for a in range(0, full, chunk):
    b = min(a + chunk, full)
    out[a:b] = _entropy_rows(
        x[a * ENT_BLOCK:b * ENT_BLOCK].reshape(b - a, ENT_BLOCK))
  if nb > full:
    tail = np.zeros((1, ENT_BLOCK), dtype=np.uint8)
    rest = x[full * ENT_BLOCK:]
    tail[0, :rest.size] = rest
    out[full] = _entropy_rows(tail)[0]
  np.clip(out, 0.0, ENT_HMAX, out=out)
  return out


def entropy_box(size: int = GEM_SIZE):
  """Pixels of the axes frame: (left col, right col, top row, bottom row).

  Pixel p covers [p, p + 1) of the continuous coordinate [0, size]. For
  size = 256: (32, 230, 30, 227).
  """
  return (int(ENT_AX_LEFT * size), int(ENT_AX_RIGHT * size),
          int((1.0 - ENT_AX_TOP) * size), int((1.0 - ENT_AX_BOTTOM) * size))


def entropy_graph(h: np.ndarray, size: int = GEM_SIZE,
                  ymax: float = ENT_YLIM) -> np.ndarray:
  """Rasterise the block-entropy plot into a size x size ink mask (0/255).

  Layout of the default matplotlib figure in the paper (Fig. 5, 8, 19):
  axes frame without ticks, y-axis = [0, ymax] without margin (0 on the
  bottom edge, ymax on the top edge of the frame), 5% x margin on each
  side. 255 = ink (frame + line).
  """
  nb = int(h.size)
  xl, xr = ENT_AX_LEFT * size, ENT_AX_RIGHT * size
  yt, yb = (1.0 - ENT_AX_TOP) * size, (1.0 - ENT_AX_BOTTOM) * size
  cl, cr, rt, rb = entropy_box(size)
  img = np.zeros((size, size), dtype=np.uint8)
  img[[rt, rb], cl:cr + 1] = 255
  img[rt:rb + 1, [cl, cr]] = 255

  y = yb - np.clip(h, 0.0, ymax) / ymax * (yb - yt)
  span = (xr - xl) / (1.0 + 2.0 * ENT_XMARGIN)   # width of the data range
  x0 = xl + ENT_XMARGIN * span
  if nb == 1:   # matplotlib draws nothing; one pixel mid x-axis instead
    img[int(y[0]), int(x0 + 0.5 * span)] = 255
    return img
  xk = x0 + np.arange(nb, dtype=np.float64) * (span / (nb - 1))
  c0, c1 = int(xk[0]), int(xk[-1])
  # Value of the polyline at both edges of each pixel column c0..c1
  edges = np.clip(np.arange(c0, c1 + 2, dtype=np.float64), xk[0], xk[-1])
  ye = np.interp(edges, xk, y)
  lo = np.minimum(ye[:-1], ye[1:])
  hi = np.maximum(ye[:-1], ye[1:])
  # Vertices inside a column (extrema between the two edges)
  vc = np.clip(xk.astype(np.int64), c0, c1) - c0
  starts = np.flatnonzero(np.r_[True, vc[1:] != vc[:-1]])
  uc = vc[starts]
  lo[uc] = np.minimum(lo[uc], np.minimum.reduceat(y, starts))
  hi[uc] = np.maximum(hi[uc], np.maximum.reduceat(y, starts))
  r0 = np.floor(lo).astype(np.int64)
  r1 = np.floor(hi).astype(np.int64)
  rows = np.arange(size)[:, None]
  img[:, c0:c1 + 1][(rows >= r0[None, :]) & (rows <= r1[None, :])] = 255
  return img


# ---------------------- B: Gray-level matrix -------------------------- #
def glcm_counts(q: np.ndarray, levels: int = GLCM_LEVELS,
                offsets=GLCM_OFFSETS,
                px_per_chunk: int = GLCM_PIXELS_PER_CHUNK) -> np.ndarray:
  """GLCM (len(offsets), levels, levels), raw counts, non-symmetric.

  P[a, i, j] = number of pairs (q[r, c] = i, q[r+dr, c+dc] = j). Processed
  in row chunks.
  """
  h, w = q.shape
  out = np.zeros((len(offsets), levels * levels), dtype=np.int64)
  rows_per_chunk = max(1, px_per_chunk // max(w, 1))
  for a, (dr, dc) in enumerate(offsets):
    c0, c1 = max(0, -dc), min(w, w - dc)
    rmax = h - dr
    if c1 <= c0 or rmax <= 0:
      continue
    for r in range(0, rmax, rows_per_chunk):
      r2 = min(r + rows_per_chunk, rmax)
      i = q[r:r2, c0:c1]
      j = q[r + dr:r2 + dr, c0 + dc:c1 + dc]
      keys = i.astype(np.int32) * levels + j
      out[a] += np.bincount(keys.ravel(), minlength=levels * levels)
  return out.reshape(len(offsets), levels, levels)


def glcm_image(p: np.ndarray, norm: str = "minmax") -> np.ndarray:
  """Arrange the 4 GLCMs as 256x256, then global min-max -> [0, 1].
  norm="log" (v1.4): log(1 + count) before the min-max."""
  m = np.block([[p[0], p[1]], [p[2], p[3]]]).astype(np.float64)
  if norm == "log":
    m = np.log1p(m)
  elif norm != "minmax":
    raise ValueError(f"unknown GLCM normalisation {norm!r}")
  lo, hi = m.min(), m.max()
  if hi <= lo:
    return np.zeros_like(m)
  return (m - lo) / (hi - lo)


# ------------------------- Channel stacking --------------------------- #
def gem_from_bytes(raw: np.ndarray, inplace: bool = False, bits: int = 16,
                   glcm_norm: str = "minmax", channels: str = "RGB"):
  """Build the GEM image (256, 256, 3) uint16/uint8 (per bits) + checks.

  inplace=True: reuse `raw` to build the grayscale image (bit shift +
  padding) to save RAM; `raw` is modified by the call.
  v1.4: glcm_norm "minmax" (v1.3) or "log" (log(1 + count) first);
  channels "RGB" or one of "R", "G", "B" -> (256, 256, 1), only that channel
  computed (the info fields of the other channels stay unset).
  """
  if channels not in CHANNEL_SETS:
    raise ValueError(f"unknown channels {channels!r}")
  want = CHANNEL_SETS[channels]
  n = int(raw.size)
  info = {}
  out = {}

  # R: Markov
  if 0 in want:
    mc = markov_counts(raw)
    r_f = markov_image(mc)
    out[0] = quantize(r_f, bits)
    info["markov_rows_used"] = int((mc.sum(axis=1) > 0).sum())
    info["markov_nz_float"] = round(float((r_f > 0).mean()), 6)
    info["markov_nz_out"] = round(float((out[0] > 0).mean()), 6)
    del mc, r_f

  # G: Entropy graph (white background, black line, as in the paper)
  if 1 in want:
    h = block_entropies(raw)
    out[1] = quantize(1.0 - entropy_graph(h) / 255.0, bits)
    info["n_blocks"] = int(h.size)
    info["entropy_block_mean"] = round(float(h.mean()), 4)
    del h

  # B: Gray-level matrix (Nataraj grayscale image, 128 levels)
  width = get_nataraj_width(n)
  height = math.ceil(n / width)
  total = height * width
  info.update(width=width, height=height, pad_bytes=total - n)
  if 2 in want:
    if inplace:
      q = raw
      np.right_shift(q, 1, out=q)
      if total != n:
        q.resize(total, refcheck=False)      # zero padding (0 >> 1 = 0)
    else:
      q = np.zeros(total, dtype=np.uint8)
      np.right_shift(raw, 1, out=q[:n])
    p = glcm_counts(q.reshape(height, width))
    del q
    pairs = p.reshape(p.shape[0], -1).sum(axis=1)
    shares = [float(p[a].max()) / pairs[a] for a in range(p.shape[0])
              if pairs[a] > 0]
    info["glcm_top_cell_share"] = round(max(shares), 6) if shares else ""
    b_f = glcm_image(p, glcm_norm)
    out[2] = quantize(b_f, bits)
    info["glcm_nz_float"] = round(float((b_f > 0).mean()), 6)
    info["glcm_nz_out"] = round(float((out[2] > 0).mean()), 6)

  gem = np.stack([out[k] for k in want], axis=-1)
  return gem, info


# ===================================================================== #
#                                Tests                                   #
# ===================================================================== #
def run_self_tests():
  rng = np.random.default_rng(7)

  # 1. Markov: compare with naive counting, all chunk sizes
  for n in (1, 2, 3, 1000, 5000):
    x = rng.integers(0, 256, size=n, dtype=np.uint8)
    ref = np.zeros((256, 256), dtype=np.int64)
    for i in range(n - 1):
      ref[x[i], x[i + 1]] += 1
    for ch in (1, 7, 999, 1 << 22):
      assert np.array_equal(markov_counts(x, ch), ref), f"Markov n={n} ch={ch}"
  # row-wise min-max: BFT and BPT give the same result
  c = rng.integers(0, 50, size=(256, 256)).astype(np.int64)
  c[5] = 0
  c[9] = 3
  s = c.sum(axis=1, keepdims=True)
  bpt = np.divide(c, s, out=np.zeros(c.shape), where=s > 0)
  lo = bpt.min(1, keepdims=True)
  rg = bpt.max(1, keepdims=True) - lo
  ref = np.divide(bpt - lo, rg, out=np.zeros(c.shape), where=rg > 0)
  assert np.allclose(markov_image(c), ref), "Markov normalisation"
  assert not markov_image(c)[5].any() and not markov_image(c)[9].any()

  # 2. Block entropy: naive reference + last-block padding + chunking
  for n in (1, 127, 128, 129, 1000, 4096):
    x = rng.integers(0, 256, size=n, dtype=np.uint8)
    nb = max(1, math.ceil(n / 128))
    pad = np.zeros(nb * 128, dtype=np.uint8)
    pad[:n] = x
    ref = np.empty(nb)
    for k in range(nb):
      cnt = np.bincount(pad[k * 128:(k + 1) * 128], minlength=256)
      pr = cnt[cnt > 0] / 128.0
      ref[k] = -(pr * np.log2(pr)).sum()
    for ch in (1, 3, 1 << 13):
      assert np.allclose(block_entropies(x, ch), ref), f"Entropy n={n}"
  assert block_entropies(np.zeros(256, np.uint8)).max() == 0
  assert abs(block_entropies(np.arange(128, dtype=np.uint8))[0] - 7.0) < 1e-12

  # 3. Entropy graph: the paper's default matplotlib layout (frame, 5% x
  #    margin, y-axis [0, 8]), continuous line
  cl, cr, rt, rb = entropy_box()
  assert (cl, cr, rt, rb) == (32, 230, 30, 227), "Axes frame misplaced"
  frame = np.zeros((256, 256), dtype=bool)
  frame[[rt, rb], cl:cr + 1] = True
  frame[rt:rb + 1, [cl, cr]] = True
  for nb in (2, 3, 100, 181, 182, 256, 257, 5000):
    h = rng.uniform(0.5, 7, size=nb)
    lit = entropy_graph(h) > 0
    assert lit[frame].all(), f"Frame missing nb={nb}"
    outside = lit.copy()
    outside[rt:rb + 1, cl:cr + 1] = False
    assert not outside.any(), f"Ink outside the frame nb={nb}"
    line = lit & ~frame
    cols = np.flatnonzero(line.any(axis=0))
    assert cols[0] == 41 and cols[-1] == 221, f"Wrong x margin nb={nb}"
    assert (np.diff(cols) == 1).all(), f"Empty column nb={nb}"
    seg = line[:, cols]
    top = seg.argmax(axis=0)
    bot = 255 - seg[::-1].argmax(axis=0)
    assert (seg.sum(axis=0) == bot - top + 1).all(), "Line not continuous"
    assert np.all(top[1:] <= bot[:-1] + 1) and np.all(top[:-1] <= bot[1:] + 1)
  # y scale: H = 0 on the bottom edge, H = 8 on the top edge of the frame,
  # 1 bit = (227.84 - 30.72) / 8 = 24.64 pixels
  for hv in (0.0, 8.0):
    assert np.array_equal(entropy_graph(np.full(10, hv)) > 0, frame), \
        f"H={hv} must coincide with the frame edge"
  for hv, row in ((4.0, 129), (7.0, 55), (6.55, 66)):
    line = (entropy_graph(np.full(10, hv)) > 0) & ~frame
    assert line[row, 41:222].all() and line.sum() == 181, f"H={hv} wrong row"
  one = (entropy_graph(np.array([4.0])) > 0) & ~frame
  assert one.sum() == 1 and one[129, 131], "Single block: one pixel mid x-axis"

  # 4. GLCM: naive loop (and skimage when available)
  def naive_glcm(img, dr, dc, lv):
    out = np.zeros((lv, lv), dtype=np.int64)
    hh, ww = img.shape
    for r in range(hh):
      for cc in range(ww):
        r2, c2 = r + dr, cc + dc
        if 0 <= r2 < hh and 0 <= c2 < ww:
          out[img[r, cc], img[r2, c2]] += 1
    return out

  for shape in ((1, 1), (1, 9), (9, 1), (7, 5), (33, 32)):
    img = rng.integers(0, 128, size=shape, dtype=np.uint8)
    for ppc in (1, 5, 1 << 22):
      p = glcm_counts(img, px_per_chunk=ppc)
      for a, (dr, dc) in enumerate(GLCM_OFFSETS):
        assert np.array_equal(p[a], naive_glcm(img, dr, dc, 128)), \
            f"GLCM {shape} angle {a} ppc={ppc}"
  try:
    from skimage.feature import graycomatrix  # noqa: PLC0415
    img = rng.integers(0, 128, size=(40, 64), dtype=np.uint8)
    sk = graycomatrix(img, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                      levels=128, symmetric=False, normed=False)
    p = glcm_counts(img)
    for a in range(4):
      assert np.array_equal(p[a], sk[:, :, 0, a].astype(np.int64)), \
          f"Differs from skimage at angle {a}"
    sk_msg = "matches skimage"
  except ImportError:
    sk_msg = "skimage not installed, naive loop only"

  # 5. Channel stacking: order, shape, inplace == not inplace
  for n in (2, 300, 70000):
    x = rng.integers(0, 256, size=n, dtype=np.uint8)
    for bits in (8, 16):
      g1, i1 = gem_from_bytes(x.copy(), inplace=False, bits=bits)
      g2, i2 = gem_from_bytes(x.copy(), inplace=True, bits=bits)
      assert g1.shape == (256, 256, 3)
      assert g1.dtype == (np.uint16 if bits == 16 else np.uint8)
      assert np.array_equal(g1, g2) and i1 == i2, f"inplace differs n={n}"
      assert np.array_equal(
          g1[..., 0], quantize(markov_image(markov_counts(x)), bits))
      eg = entropy_graph(block_entropies(x))
      assert np.array_equal(g1[..., 1] == 0, eg > 0)   # ink = 0, bg = max
      assert g1[..., 1].max() in (0, (1 << bits) - 1)
    g8, _ = gem_from_bytes(x.copy(), bits=8)
    g16, _ = gem_from_bytes(x.copy(), bits=16)
    assert np.abs(g16.astype(np.float64) / 65535 * 255 - g8).max() <= 0.5 + 1e-9
    # v1.4: B with log(1 + count); one channel = that channel of the RGB image
    for norm in ("minmax", "log"):
      full, fi = gem_from_bytes(x.copy(), bits=16, glcm_norm=norm)
      q = np.zeros(math.ceil(n / get_nataraj_width(n)) * get_nataraj_width(n), np.uint8)
      np.right_shift(x, 1, out=q[:n])
      pc = glcm_counts(q.reshape(-1, get_nataraj_width(n)))
      m = np.block([[pc[0], pc[1]], [pc[2], pc[3]]]).astype(np.float64)
      m = np.log1p(m) if norm == "log" else m
      ref = (m - m.min()) / (m.max() - m.min()) if m.max() > m.min() else 0 * m
      assert np.array_equal(full[..., 2], quantize(ref, 16)), f"B {norm} n={n}"
      assert np.array_equal(full[..., :2], g16[..., :2]), "R/G depend on --glcm-norm"
      for ch, k in (("R", 0), ("G", 1), ("B", 2)):
        for inplace in (False, True):
          one, oi = gem_from_bytes(x.copy(), inplace=inplace, bits=16,
                                   glcm_norm=norm, channels=ch)
          assert one.shape == (256, 256, 1) and np.array_equal(one[..., 0], full[..., k]), \
              f"channel {ch} n={n} {norm}"
          assert all(oi[f] == fi[f] for f in oi), f"info {ch} n={n}"
    if n == 70000:
      gl, _ = gem_from_bytes(x.copy(), bits=16, glcm_norm="log")
      assert (gl[..., 2] > 0).mean() >= (g16[..., 2] > 0).mean()
      assert gl[..., 2].mean() > g16[..., 2].mean(), "log B not brighter"

  # 5b. Nataraj width table at the boundaries (1 kB = 1024 bytes)
  for nbytes, wd in ((10 * 1024 - 1, 32), (10 * 1024, 64), (30 * 1024, 128),
                     (60 * 1024, 256), (100 * 1024, 384), (200 * 1024, 512),
                     (500 * 1024, 768), (1000 * 1024, 768),
                     (1000 * 1024 + 1, 1024)):
    assert get_nataraj_width(nbytes) == wd, f"Wrong width at {nbytes} bytes"

  # 6. 16-bit PNG: write, read back, compare every value
  import tempfile  # noqa: PLC0415
  arr = rng.integers(0, 65536, size=(256, 256, 3)).astype(np.uint16)
  with tempfile.TemporaryDirectory() as td:
    fp = Path(td) / "t.png"
    write_png16(fp, arr)
    assert np.array_equal(read_png16(fp), arr), "PNG16 round trip differs"
    g1 = arr[..., 1:2].copy()                      # v1.4: 16-bit grayscale
    write_png16(fp, g1)
    assert np.array_equal(read_png16(fp), g1), "PNG16 gray round trip differs"
    with Image.open(fp) as im:                     # a standard reader agrees
      assert im.size == (256, 256) and im.mode.startswith("I")
      assert np.array_equal(np.asarray(im).astype(np.uint16), g1[..., 0]), \
          "Pillow reads the 16-bit gray PNG differently"

  # 7. Header restoration from disarmed_manifest.csv + SHA never blocks
  with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    body = bytearray(rng.integers(0, 256, 5000, dtype=np.uint8).tobytes())
    body[0:2] = b"MZ"
    good = hashlib.sha256(bytes(body)).hexdigest()
    body[0:2] = b"\x00\x00"
    (td / "in" / "c").mkdir(parents=True)
    (td / "out" / "c").mkdir(parents=True)
    names = {"ok": good, "other": "f" * 64, "size": "e" * 64,
             "nomf": "d" * 64}
    for key, nm in names.items():
      data = bytes(body) + (b"\x01" if key == "size" else b"")
      (td / "in" / "c" / f"{nm}.bin").write_bytes(data)
    man = {("c", f"{names[k]}.bin"): ("4D5A", 5000)
           for k in ("ok", "other", "size")}
    cfg = {"missing_header": "default", "overwrite": True, "bits": 16,
           "manifest_loaded": True, "glcm_norm_mode": "log", "channels": "RGB"}

    def run(key):
      nm = names[key]
      job = ("c", str(td / "in" / "c" / f"{nm}.bin"),
             str(td / "out" / "c" / f"{nm}.png"), nm, None,
             f"c/{nm}.bin", f"c/{nm}.png", man.get(("c", f"{nm}.bin")))
      return convert_one_file(job, cfg)

    r = run("ok")
    assert (r["status"], r["header_src"], r["manifest_match"], r["sha_match"],
            r["header_set"]) == ("ok", "manifest", 1, 1, "4D5A"), r
    r = run("other")     # SHA mismatch (e.g. BODMAS): image still created
    assert (r["status"], r["sha_match"]) == ("ok", 0), r
    r = run("size")      # size differs from the manifest: refused
    assert (r["status"], r["manifest_match"]) == ("error", 0), r
    assert not (td / "out" / "c" / f"{names['size']}.png").exists()
    r = run("nomf")      # no manifest entry: default 4D5A, reported
    assert (r["status"], r["header_src"], r["manifest_match"]) == \
        ("ok", "default", "missing"), r
    for bits in (8, 16):                           # v1.4: one channel, 8 and 16 bit
      cfg.update(bits=bits, channels="B")
      r = run("ok")
      assert (r["status"], r["verify"]) == ("ok", 1), r
      img = td / "out" / "c" / f"{names['ok']}.png"
      with Image.open(img) as im:
        assert im.size == (256, 256) and (im.mode == "L" if bits == 8 else im.mode.startswith("I"))

  print(f"[OK] All GEM self-tests passed (Markov, entropy, graph, GLCM"
        f" {sk_msg}, channel stacking, GLCM log / min-max, single channels,"
        f" 16-bit RGB / gray PNG, manifest check).")


# ===================================================================== #
#                            Infrastructure                              #
# ===================================================================== #
def utf8_stdio():
  """Avoid UnicodeEncodeError when stdout/stderr is redirected on Windows.

  When printing to a file or pipe, Python on Windows uses cp1252, which
  cannot encode non-ASCII paths or class names and would abort the run.
  Switch to UTF-8.
  """
  for stream in (sys.stdout, sys.stderr):
    enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
    if enc != "utf8" and hasattr(stream, "reconfigure"):
      stream.reconfigure(encoding="utf-8", errors="replace")


def parse_bin_name(bin_path: Path):
  """'<id>_4D5A.bin' -> ('<id>', '4D5A');  '<id>.bin' -> ('<id>', None)."""
  stem = bin_path.stem
  base, sep, tail = stem.rpartition("_")
  if sep and base and HEX4.match(tail):
    return base, tail.upper()
  return stem, None


def find_manifest(in_root: Path, explicit):
  """Locate disarmed_manifest.csv: --manifest, else <input>/, else the data
  root that symlinks created by dedup.py --export-only point into."""
  if explicit:
    p = Path(explicit).resolve()
    if not p.is_file():
      raise SystemExit(f"[x] --manifest not found: {p}")
    return p
  cands = [in_root / MANIFEST_NAME]
  for cls_dir in sorted(d for d in in_root.iterdir() if d.is_dir()):
    link = next((f for f in cls_dir.glob("*.bin")
                 if f.is_symlink() and f.exists()), None)
    if link is not None:
      # dedup exports DATA_ROOT/<label>/<file> -> manifest is in DATA_ROOT
      cands.append(link.resolve().parent.parent / MANIFEST_NAME)
      break
  return next((c for c in cands if c.is_file()), None)


def load_manifest(path: Path) -> dict:
  """{(class_label, disarmed_filename): (orig_first_2bytes_hex, size)}."""
  out = {}
  with open(path, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    missing = [c for c in MANIFEST_COLS if c not in (reader.fieldnames or [])]
    if missing:
      raise SystemExit(f"[x] {path} lacks columns {missing}")
    for r in reader:
      hx = (r["orig_first_2bytes_hex"] or "").strip().upper()
      if not HEX4.match(hx):
        raise SystemExit(f"[x] {path}: invalid orig_first_2bytes_hex {hx!r}")
      out[(r["class_label"], r["disarmed_filename"])] = (
          hx, int(r["file_size_bytes"]))
  return out


def clean_tmp_files(out_root: Path) -> int:
  """Remove leftover <class>/*.png.tmp only; NEVER deletes .png files."""
  n = 0
  for p in out_root.glob("*/*.png.tmp"):
    if p.is_file():
      p.unlink()
      n += 1
  return n


def guard_output_dir(out_root: Path):
  """Refuse an -o directory not created by this script that already holds
  images or another config."""
  if (out_root / "gem_config.json").exists():
    return
  foreign_cfg = sorted(p.name for p in out_root.glob("*_config.json"))
  has_png = next(out_root.glob("*/*.png"), None) is not None
  if foreign_cfg or has_png:
    why = (f"contains {', '.join(foreign_cfg)}" if foreign_cfg
           else "already contains .png images")
    raise SystemExit(
        f"[x] Output directory {out_root} {why} but has no gem_config.json"
        " -> it does not look like a GEM image directory of this script.\n"
        "    Check -o (use a new or empty directory). Nothing was written."
    )


def convert_one_file(job, cfg):
  cls_name, src, dst, sample_id, header_hex, src_rel, out_rel, man = job
  row = {k: "" for k in LOG_FIELDS}
  row.update(
      class_label=cls_name, sample_id=sample_id, src_rel=src_rel, out_rel=out_rel
  )
  out_path = Path(dst)
  tmp_path = out_path.with_name(out_path.name + ".tmp")
  try:
    raw = np.fromfile(src, dtype=np.uint8)
    n = int(raw.size)
    row["file_size"] = n
    if n < 2:
      raise ValueError("file shorter than 2 bytes")
    cur = raw[:2].tobytes().hex().upper()
    row["header_orig"] = cur

    # --- 1. Check against disarmed_manifest.csv ---
    if man is not None:
      exp_hex, exp_size = man
      problems = []
      if n != exp_size:
        problems.append(f"size {n} != {exp_size}")
      if cur != DISARMED_HEADER:
        problems.append(f"first 2 bytes {cur} != {DISARMED_HEADER}")
      if problems:
        row["manifest_match"] = 0
        raise ValueError(f"does not match {MANIFEST_NAME}: "
                         + "; ".join(problems))
      row["manifest_match"] = 1
    else:
      row["manifest_match"] = "missing" if cfg["manifest_loaded"] else "na"

    # --- 2. Restore the first 2 bytes (in memory only) ---
    if header_hex is not None:
      hx, row["header_src"] = header_hex, "suffix"
    elif cfg["missing_header"] == "keep":
      hx, row["header_src"] = None, "keep"
    elif man is not None:
      hx, row["header_src"] = man[0], "manifest"
    elif cfg["missing_header"] == "default":
      hx, row["header_src"] = "4D5A", "default"
    else:
      raise ValueError(
          "no header suffix in the file name and no manifest entry"
          " (see --missing-header / --manifest)"
      )
    if hx is not None:
      raw[0] = int(hx[0:2], 16)
      raw[1] = int(hx[2:4], 16)
    row["header_set"] = raw[:2].tobytes().hex().upper()

    # --- 3. SHA-256 (recorded only; never blocks the image) ---
    sha = hashlib.sha256(raw).hexdigest()
    row["sha256_restored"] = sha
    row["sha_match"] = (
        int(sha == sample_id.lower()) if HEX64.match(sample_id) else "na"
    )

    if out_path.exists() and not cfg["overwrite"]:
      row["status"] = "skipped_exists"
      return row

    # --- 4. The three GEM channels (raw is reused to save RAM) ---
    gem, info = gem_from_bytes(raw, inplace=True, bits=cfg["bits"],
                               glcm_norm=cfg.get("glcm_norm_mode", "minmax"),
                               channels=cfg.get("channels", "RGB"))
    del raw
    row.update(info)

    if cfg["bits"] == 16:
      write_png16(tmp_path, gem)
    else:
      Image.fromarray(gem if gem.shape[2] == 3 else gem[..., 0]).save(
          tmp_path, format="PNG")            # uint8 HxWx3 -> RGB, HxW -> L
    os.replace(tmp_path, out_path)

    # --- 5. Round-trip check (always on; images are only 256x256) ---
    if cfg["bits"] == 16:
      back = read_png16(out_path)
    else:
      with Image.open(out_path) as im:
        back = np.asarray(im.convert("RGB" if gem.shape[2] == 3 else "L"),
                          dtype=np.uint8).reshape(gem.shape)
    ok = back.shape == gem.shape and np.array_equal(back, gem)
    row["verify"] = int(ok)
    if not ok:
      raise ValueError("image read back does not match the generated data")

    row["status"] = "ok"
    return row
  except Exception as e:  # noqa: BLE001
    if tmp_path.exists():
      tmp_path.unlink()
    row["status"] = "error"
    row["error"] = str(e)
    return row


def check_config(out_root: Path, cfg: dict) -> bool:
  """Prevent mixing images made with different parameters in one directory.

  Returns True if this full --overwrite run starts on a directory holding
  images made with other (or unknown) parameters: old images stay mixed in
  -o until this run finishes. That flag is stored in gem_config.json
  (stale_images_possible) so that the next run does not reuse old images if
  this one is interrupted.
  """
  cfg_path = out_root / "gem_config.json"
  full_overwrite = cfg["overwrite"] and not cfg["limit"]
  if not cfg_path.exists():
    return False   # guard_output_dir ensures -o then holds no images
  try:
    with open(cfg_path, encoding="utf-8") as f:
      data = json.load(f)
    old = data.get("conversion", {})
    stale = bool(data.get("stale_images_possible"))
  except (OSError, ValueError, AttributeError) as e:
    if full_overwrite:
      return True
    raise SystemExit(
        f"[x] Cannot read {cfg_path} ({e}).\n"
        "    The parameters of the existing images are unknown. Use another"
        " -o directory, or run everything with --overwrite (without"
        " --limit)."
    ) from e
  diff = {
      k: (old.get(k), cfg[k]) for k in CONVERSION_KEYS if old.get(k) != cfg[k]
  }
  if full_overwrite:
    return stale or bool(diff)
  if stale:
    raise SystemExit(
        "[x] A previous --overwrite run that changed parameters did not"
        " finish: -o may still contain images made with the old"
        " parameters.\n"
        "    Run everything again with --overwrite (without --limit)."
    )
  if diff:
    lines = "\n".join(
        f"  {k}: old={a!r} new={b!r}" for k, (a, b) in diff.items()
    )
    raise SystemExit(
        "[x] The output directory holds images made with other parameters:\n"
        + lines
        + "\n    Use another -o directory, or add --overwrite to regenerate"
        " everything."
    )
  return False


PARTIAL_LOG = "gem_log.partial.csv"
# Peak RAM of one process ~ factor * file size + MEM_BASE. Measured: an
# 87 MB file -> ~215 MB (grayscale image built in place on the byte array,
# all other steps chunked). The factor below is deliberately generous.
MEM_PER_BYTE = 2
MEM_BASE = 250 * 1024 * 1024


def load_prev_rows(out_root: Path) -> dict:
  """Valid log rows of earlier runs (finished log + partial log)."""
  prev = {}
  for name in ("gem_log.csv", PARTIAL_LOG):
    p = out_root / name
    if not p.exists():
      continue
    try:
      with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
          if (r.get("status") in ("ok", "skipped_exists")
              and r.get("width") and r.get("out_rel")):   # v1.4: width is set for every channel choice
            prev[r["out_rel"]] = {k: r.get(k, "") for k in LOG_FIELDS}
    except (OSError, csv.Error, UnicodeDecodeError) as e:
      print(f"[!] Ignoring {name} (cannot read it: {e}).")
  return prev


def _mem_available() -> int:
  try:
    with open("/proc/meminfo", encoding="ascii") as f:
      for line in f:
        if line.startswith("MemAvailable:"):
          return int(line.split()[1]) * 1024
  except OSError:
    pass
  return 0


def warn_memory(todo, workers: int):
  """Warn if the largest files could exhaust RAM when run in parallel."""
  if not todo:
    return
  sizes = sorted((os.path.getsize(j[1]) for j in todo), reverse=True)
  per_max = MEM_PER_BYTE * sizes[0] + MEM_BASE
  worst = sum(MEM_PER_BYTE * s + MEM_BASE for s in sizes[:workers])
  avail = _mem_available()
  mb = 1024 * 1024
  print(f"[i] Largest file {sizes[0] / mb:.0f} MB -> ~{per_max / mb:.0f} MB"
        f" RAM; worst case {workers} processes at once ~{worst / mb:.0f} MB"
        + (f" (available RAM: {avail / mb:.0f} MB)" if avail else ""))
  if avail and worst > 0.8 * avail:
    k = 1
    while k < workers and sum(MEM_PER_BYTE * s + MEM_BASE
                              for s in sizes[:k + 1]) <= 0.8 * avail:
      k += 1
    print(f"[!] RAM may run out. Consider --workers {k} (or more VM RAM).")


def write_config(out_root: Path, in_root: Path, cfg: dict, counts,
                 stale: bool = False):
  """Write gem_config.json atomically (counts=None while running)."""
  data = {
      "script": "bin_to_gem.py v1.4",
      "read_hint": (
          f"16-bit: tf.io.decode_png(..., channels={len(CHANNEL_SETS[cfg['channels']])},"
          " dtype=tf.uint16); float = x / 65535.0 -> 0-1 (as in the paper),"
          " or x / 257.0 -> 0-255"
          if cfg["bits"] == 16 else "8-bit PNG"),
      "paper_notes": paper_notes(cfg),
      "created": datetime.now().isoformat(timespec="seconds"),
      "status": "running" if counts is None else "finished",
      "stale_images_possible": bool(stale),
      "reference": ("Conti, Khandhar & Vinod (2022), Computers & Security 122,"
                    " 102887 - GEM image (Sec. 3.2-3.3)"),
      "input_root": str(in_root),
      "disarm_manifest": cfg["manifest_path"],
      "limit": cfg["limit"] or None,
      "conversion": {k: cfg[k] for k in CONVERSION_KEYS},
      "nataraj_table_kb": (
          "[<10:32, <30:64, <60:128, <100:256, <200:384,"
          " <500:512, <=1000:768, >1000:1024], 1KB=1024B"
      ),
      "versions": {
          "python": platform.python_version(),
          "numpy": np.__version__,
          "pillow": PIL.__version__,
      },
      "counts": counts,
  }
  path = out_root / "gem_config.json"
  tmp = out_root / "gem_config.json.tmp"
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
  os.replace(tmp, path)


def collect_jobs(in_root: Path, out_root: Path, manifest):
  jobs = []
  class_totals = defaultdict(int)
  by_out = defaultdict(list)
  by_id = defaultdict(set)
  n_symlink = 0
  broken = []

  for cls_dir in sorted(d for d in in_root.iterdir() if d.is_dir()):
    cls_name = cls_dir.name
    for bin_path in sorted(cls_dir.glob("*.bin")):
      if bin_path.is_symlink():
        if not bin_path.exists():
          broken.append(bin_path.relative_to(in_root).as_posix())
          continue
        n_symlink += 1
      if not bin_path.is_file():
        continue
      sample_id, header_hex = parse_bin_name(bin_path)
      out_path = out_root / cls_name / f"{sample_id}.png"
      man = manifest.get((cls_name, bin_path.name)) if manifest else None
      jobs.append((
          cls_name,
          str(bin_path),
          str(out_path),
          sample_id,
          header_hex,
          bin_path.relative_to(in_root).as_posix(),
          out_path.relative_to(out_root).as_posix(),
          man,
      ))
      class_totals[cls_name] += 1
      by_out[str(out_path)].append(bin_path.name)
      by_id[sample_id].add(cls_name)

  collisions = {k: v for k, v in by_out.items() if len(v) > 1}
  if collisions:
    msg = "\n".join(
        f"  {Path(k).name} <- {v}" for k, v in list(collisions.items())[:20]
    )
    raise SystemExit(
        f"[x] {len(collisions)} duplicate image names (showing at most"
        f" 20):\n{msg}"
    )

  if n_symlink:
    print(f"[i] {n_symlink} .bin files are symlinks (their targets are"
          " processed).")
  if broken:
    print(f"[!] {len(broken)} broken .bin symlinks -> skipped:"
          f" {broken[:5]}{' ...' if len(broken) > 5 else ''}")

  cross = {k: sorted(v) for k, v in by_id.items() if len(v) > 1}
  return jobs, class_totals, cross


def make_preview(out_root: Path, rows, k: int, bits: int):
  """gem_preview.png: first K images per class; 4 tiles each: RGB | R | G | B
  (1 tile for a 1-channel set)."""
  by_cls = defaultdict(list)
  for r in rows:
    if r["status"] in ("ok", "skipped_exists"):
      by_cls[r["class_label"]].append(r["out_rel"])
  if not by_cls:
    return None
  t, gap = GEM_SIZE // 2, 2
  cell_w = 4 * t + 3 * gap
  classes = sorted(by_cls)
  sheet_w = k * cell_w + (k - 1) * 8
  sheet_h = len(classes) * t + (len(classes) - 1) * 8
  sheet = Image.new("RGB", (sheet_w, sheet_h), (40, 40, 40))
  for ci, cls in enumerate(classes):
    for si, rel in enumerate(by_cls[cls][:k]):
      fp = out_root / rel
      if bits == 16:
        a8 = (read_png16(fp).astype(np.uint32) * 255 // 65535).astype(np.uint8)
        im = Image.fromarray(a8 if a8.shape[2] == 3 else a8[..., 0])
      else:
        with Image.open(fp) as f:
          im = f.convert(f.mode if f.mode in ("RGB", "L") else "RGB")
      if im.mode == "L":                       # v1.4: one channel (--channels R/G/B)
        tiles = [im.convert("RGB")]
      else:
        tiles = [im] + [Image.merge("RGB", (b, b, b)) for b in im.split()]
      x0, y0 = si * (cell_w + 8), ci * (t + 8)
      for ti, tile in enumerate(tiles):
        # BOX (2x2 average): NEAREST would drop the 1-px frame/line of G
        sheet.paste(tile.resize((t, t), Image.BOX),
                    (x0 + ti * (t + gap), y0))
  path = out_root / "gem_preview.png"
  sheet.save(path)
  return path, classes


def run_conversion(args):
  t0 = time.time()
  in_root = Path(args.input).resolve()
  out_root = Path(args.output).resolve()

  if not in_root.is_dir():
    raise SystemExit(f"[x] Input directory not found: {in_root}")
  if (
      in_root == out_root
      or in_root in out_root.parents
      or out_root in in_root.parents
  ):
    raise SystemExit("[x] Input (-i) and output (-o) must be separate"
                     " directories.")

  manifest_path = None
  manifest = None
  if not args.no_manifest:
    manifest_path = find_manifest(in_root, args.manifest)
    if manifest_path is not None:
      manifest = load_manifest(manifest_path)
      print(f"[i] Disarm manifest: {manifest_path} ({len(manifest)} entries)")
    else:
      print(f"[i] No {MANIFEST_NAME} found (pass --manifest PATH): the first"
            " 2 bytes are restored to 4D5A by default, without the size /"
            " header check.")

  cfg = {
      "size": GEM_SIZE,
      "channel_order": CHANNEL_ORDER,
      "missing_header": args.missing_header,
      "markov_norm": MARKOV_NORM,
      "entropy": ENT_DESC,
      "entropy_render": ENT_RENDER,
      "glcm_width_mode": "nataraj",
      "glcm_quant": GLCM_QUANT,
      "glcm": GLCM_DESC,
      "glcm_layout": GLCM_LAYOUT,
      "glcm_norm": GLCM_NORMS[args.glcm_norm],
      "glcm_norm_mode": args.glcm_norm,
      "channels": args.channels,
      "bits": args.bits,
      "quantization": quant_desc(args.bits),
      "overwrite": args.overwrite,
      "limit": args.limit,
      "manifest_loaded": manifest is not None,
      "manifest_path": str(manifest_path) if manifest_path else None,
  }

  stale = False
  if out_root.exists():
    if not out_root.is_dir():
      raise SystemExit(f"[x] -o is not a directory: {out_root}")
    guard_output_dir(out_root)
    stale = check_config(out_root, cfg)

  jobs, class_totals, cross = collect_jobs(in_root, out_root, manifest)
  if not jobs:
    raise SystemExit(
        f"[x] No .bin files found in the class directories of: {in_root}"
    )

  out_root.mkdir(parents=True, exist_ok=True)
  n_tmp = clean_tmp_files(out_root)
  if n_tmp:
    print(f"[i] Removed {n_tmp} leftover .png.tmp files from an earlier run.")

  if not args.limit:
    expected = {j[2] for j in jobs}
    orphans = [p for p in out_root.glob("*/*.png") if str(p) not in expected]
    if orphans:
      print(f"[!] {len(orphans)} .png images in -o match no .bin file (NOT"
            " deleted; check them manually).")

  total_full = len(jobs)
  if args.limit and args.limit < total_full:
    idx = np.linspace(0, total_full - 1, args.limit).round().astype(int)
    jobs = [jobs[i] for i in sorted(set(idx.tolist()))]
    class_totals = defaultdict(int)
    for j in jobs:
      class_totals[j[0]] += 1
    print(f"[i] --limit: running only {len(jobs)}/{total_full} evenly spaced"
          " samples.")

  for cls_name in class_totals:
    (out_root / cls_name).mkdir(parents=True, exist_ok=True)

  if cross:
    print(
        f"[!] {len(cross)} sample_ids appear in several classes -> written to"
        " gem_cross_class.csv"
    )
    with open(
        out_root / "gem_cross_class.csv", "w", newline="", encoding="utf-8"
    ) as f:
      w = csv.writer(f)
      w.writerow(["sample_id", "classes"])
      for k, v in sorted(cross.items()):
        w.writerow([k, ";".join(v)])

  prev = {} if args.overwrite else load_prev_rows(out_root)
  reused = {}
  todo = []
  for j in jobs:
    if j[6] in prev and Path(j[2]).exists():
      r = dict(prev[j[6]])
      r["status"] = "skipped_exists"
      reused[j[6]] = r
    else:
      todo.append(j)
  if reused:
    print(f"[i] Reusing the log of {len(reused)} existing images (not"
          " recomputed).")

  total = len(todo)
  max_w = 61 if sys.platform == "win32" else 1 << 16
  workers = max(1, min(args.workers or os.cpu_count() or 1, max_w))
  warn_memory(todo, workers)
  print(
      f"=== .BIN -> GEM IMAGE 256x256 (Markov | entropy graph | GLCM)"
      f" | {total} samples | {workers} processes ==="
  )

  write_config(out_root, in_root, cfg, counts=None, stale=stale)

  worker_fn = partial(convert_one_file, cfg=cfg)
  chunksize = max(1, min(16, total // (workers * 8) if total else 1))
  report_every = max(1, min(100, total // 20 if total >= 20 else total))

  partial_path = out_root / PARTIAL_LOG
  new_partial = not partial_path.exists()
  new_rows = {}
  with open(partial_path, "a", newline="", encoding="utf-8") as pf, \
       ProcessPoolExecutor(max_workers=workers) as ex:
    pw = csv.DictWriter(pf, fieldnames=LOG_FIELDS)
    if new_partial:
      pw.writeheader()
    for i, row in enumerate(ex.map(worker_fn, todo, chunksize=chunksize), 1):
      new_rows[row["out_rel"]] = row
      pw.writerow(row)
      pf.flush()
      if row["status"] == "error":
        print(f"[!] Error: {row['src_rel']}: {row['error']}")
      if i % report_every == 0 or i == total:
        el = time.time() - t0
        eta = el / i * (total - i)
        print(
            f"    -> {i}/{total} ({i / max(el, 1e-3):.1f} samples/s,"
            f" {el:.0f}s, ~{eta:.0f}s left)"
        )

  el_total = time.time() - t0
  if args.limit and total and len(jobs) < total_full:
    est_full = el_total * (total_full / total)
    print(
        f"[i] Trial run of {total} samples took {el_total:.1f}s -> estimate"
        f" for all {total_full} samples: ~{est_full / 60:.1f} min"
        f" ({est_full:.0f}s)."
    )

  rows = [reused.get(j[6]) or new_rows[j[6]] for j in jobs]
  tmp_log = out_root / "gem_log.csv.tmp"
  with open(tmp_log, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
    w.writeheader()
    w.writerows(rows)
  os.replace(tmp_log, out_root / "gem_log.csv")
  partial_path.unlink(missing_ok=True)

  stats = defaultdict(lambda: defaultdict(int))
  for r in rows:
    s = stats[r["class_label"]]
    s[r["status"]] += 1
    if str(r["manifest_match"]) == "1":
      s["manifest_ok"] += 1
    if str(r["sha_match"]) == "0":
      s["sha_mismatch"] += 1

  cols = ["ok", "skipped_exists", "error", "manifest_ok", "sha_mismatch"]
  head = ["CLASS", "BIN", "OK", "SKIPPED", "ERROR", "MANIFEST OK",
          "SHA MISMATCH"]
  widths = [14, 8, 8, 8, 6, 11, 12]
  fmt_row = lambda vals: " | ".join(  # noqa: E731
      f"{str(v):<{wd}}" if i == 0 else f"{str(v):>{wd}}"
      for i, (v, wd) in enumerate(zip(vals, widths))
  )
  sep = "-" * (sum(widths) + 3 * (len(widths) - 1))
  lines = [sep.replace("-", "="), fmt_row(head), sep]
  csv_rows = []
  totals = [0] * (len(cols) + 1)
  for cls_name in sorted(class_totals):
    vals = [class_totals[cls_name]] + [stats[cls_name][c] for c in cols]
    totals = [a + b for a, b in zip(totals, vals)]
    lines.append(fmt_row([cls_name] + vals))
    csv_rows.append([cls_name] + vals)
  lines += [sep, fmt_row(["TOTAL"] + totals), sep.replace("-", "=")]
  table = "\n".join(lines)
  print("\n" + table)

  # Fraction of non-zero cells before / after quantisation of R and B
  qlines = ["", f"Mean fraction of non-zero cells, real value -> PNG"
                f" {args.bits}-bit",
            f"  {'CLASS':<14} {'R Markov':>17} | {'B GLCM':>17}"]
  def _pair(sel, key):          # v1.4: "-" when the channel was not made (--channels)
    v = [r for r in sel if r.get(f"{key}_nz_out") not in (None, "")]
    if not v:
      return f"{'-':>17}"
    return (f"{np.mean([float(r[key + '_nz_float']) for r in v]):.4f} ->"
            f" {np.mean([float(r[key + '_nz_out']) for r in v]):.4f}")

  for cls_name in sorted(class_totals):
    sel = [r for r in rows if r["class_label"] == cls_name
           and r.get("status") in ("ok", "skipped_exists")]
    if sel:
      qlines.append(f"  {cls_name:<14} {_pair(sel, 'markov')} |"
                    f" {_pair(sel, 'glcm')}")
  qtxt = "\n".join(qlines)
  print(qtxt)

  with open(out_root / "gem_summary.txt", "w", encoding="utf-8") as f:
    f.write(table + "\n" + qtxt + "\n")
  with open(
      out_root / "gem_summary.csv", "w", newline="", encoding="utf-8"
  ) as f:
    w = csv.writer(f)
    w.writerow(["class_label", "input_bin"] + cols)
    w.writerows(csv_rows)
    w.writerow(["TOTAL"] + totals)

  n_err = totals[cols.index("error") + 1]
  # Old images (old parameters) are certainly gone only if this
  # --overwrite run had no errors
  stale_end = stale and bool(n_err)
  write_config(out_root, in_root, cfg,
               counts=dict(zip(["input_bin"] + cols, totals)), stale=stale_end)

  if args.preview:
    res = make_preview(out_root, rows, args.preview, args.bits)
    if res:
      print(f"[i] Preview: {res[0]} (rows = {', '.join(res[1])}; each"
            " sample: RGB | R Markov | G entropy | B GLCM)")

  print(f"\n[+] Done in {el_total:.1f}s. Images + logs: {out_root}")
  print_final_notes(rows, n_err, stale_end, cfg, "gem_log.csv")
  return 1 if n_err else 0


def print_final_notes(rows, n_err, stale_end, cfg, log_name):
  if stale_end:
    print(f"[!] {n_err} samples failed in an --overwrite run that changed"
          " parameters: their old images (if any) are still in -o. Fix the"
          " errors and run again with --overwrite.")
  n_man_bad = sum(1 for r in rows if str(r["manifest_match"]) == "0")
  if n_man_bad:
    print(f"[!] {n_man_bad} files do not match {MANIFEST_NAME} (size or"
          " first 2 bytes) -> no image. They are not the files disarm_only.py"
          f" wrote; filter manifest_match=0 in {log_name}.")
  n_missing = sum(1 for r in rows if r["manifest_match"] == "missing")
  if n_missing:
    print(f"[!] {n_missing} files have no entry in {MANIFEST_NAME}; their"
          " header was restored with --missing-header"
          f" {cfg['missing_header']} (filter manifest_match=missing in"
          f" {log_name}).")
  n_sha = sum(1 for r in rows if str(r["sha_match"]) == "0")
  if n_sha:
    if cfg["missing_header"] == "keep":
      print(f"[i] {n_sha} samples: SHA-256 differs from the file name. This"
            " is expected with --missing-header keep (header not restored).")
    else:
      print(f"[i] {n_sha} samples: SHA-256 of the restored bytes differs from"
            " the file name; images were created anyway. This is expected"
            " when the name is the hash of the original binary and the"
            " publisher modified the file before release (e.g. BODMAS"
            " disarmed malware). Otherwise check these files (filter"
            f" sha_match=0 in {log_name}).")


def main():
  utf8_stdio()
  p = argparse.ArgumentParser(
      description=(
          "Convert deduplicated, disarmed .bin files into 256x256 GEM images"
          " (Conti et al., 2022): R=Markov, G=entropy graph, B=gray-level"
          " matrix (GLCM)."
      )
  )
  p.add_argument("--self-test", action="store_true",
                 help="Run the self-tests and exit")
  p.add_argument("-i", "--input",
                 help="Directory of deduplicated .bin files (one sub-directory"
                      " per class)")
  p.add_argument("-o", "--output", help="Output directory for the .png images")
  p.add_argument(
      "--manifest",
      default=None,
      help=f"Path to {MANIFEST_NAME} written by disarm_only.py (default:"
           " looked up in -i, then in the data root the -i symlinks point"
           " into)",
  )
  p.add_argument("--no-manifest", action="store_true",
                 help=f"Do not use {MANIFEST_NAME} even if it is found")
  p.add_argument(
      "--missing-header",
      choices=["error", "default", "keep"],
      default="default",
      help=(
          "Files without a header suffix in the name and without a manifest"
          " entry: default = restore 4D5A (default), keep = leave the bytes"
          " unchanged (also ignores the manifest header), error = refuse"
      ),
  )
  p.add_argument(
      "--overwrite",
      action="store_true",
      help="Regenerate and overwrite the images of the current jobs (never"
           " deletes files; default: skip existing images)",
  )
  p.add_argument(
      "--bits",
      type=int,
      choices=[8, 16],
      default=16,
      help="PNG depth per channel: 16 (default, close to the paper's real"
           " values) or 8 (8-bit loader compatible, loses small cells)",
  )
  p.add_argument(
      "--glcm-norm",
      choices=sorted(GLCM_NORMS),
      default="log",
      help="B channel (GLCM): log = log(1 + count) then global min-max"
           " (default, v1.4); minmax = raw counts, global min-max (v1.3,"
           " nearly black)",
  )
  p.add_argument(
      "--channels",
      choices=list(CHANNEL_SETS),
      default="RGB",
      help="RGB = GEM image (default); R, G or B = only that channel"
           " (Markov, entropy graph, GLCM) as a 1-channel grayscale PNG",
  )
  p.add_argument("--allow-sha-mismatch", action="store_true",
                 help=argparse.SUPPRESS)   # no-op since v1.3, kept for old commands
  p.add_argument("--limit", type=int, default=0,
                 help="Run only N evenly spaced samples (timing / trial run)")
  p.add_argument("--preview", type=int, default=0, metavar="K",
                 help="Write gem_preview.png with K images per class (split"
                      " into channels)")
  p.add_argument("--workers", type=int, default=None,
                 help="Number of processes (default: all cores)")
  args = p.parse_args()

  if args.self_test:
    run_self_tests()
    sys.exit(0)
  if not args.input or not args.output:
    p.error("-i/--input and -o/--output are required (or use --self-test)")
  if args.limit < 0 or args.preview < 0:
    p.error("--limit and --preview must be >= 0")
  if args.manifest and args.no_manifest:
    p.error("--manifest and --no-manifest are mutually exclusive")
  if args.allow_sha_mismatch:
    print("[i] --allow-sha-mismatch is no longer needed (a SHA-256 mismatch"
          " never blocks an image); ignored.")

  sys.exit(run_conversion(args))


if __name__ == "__main__":
  main()
