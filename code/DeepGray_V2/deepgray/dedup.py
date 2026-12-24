"""Step ② · De-duplication on the RAW BINARIES, before the conversion to grayscale images.

Follows the group's guideline "Applying the binary de-duplication formulas" (16 Oct 2026):

  Step 1 · SHA-256 (Hussain et al., 2026, section 3.7)
      h_i = SHA-256(F_i),   D_exact(i, j) = 1 if h_i = h_j
  Step 2 · Jaccard on byte n-grams (Broder, 1997; BitShred, Jang et al., 2011)
      S(F, n) = { F[k..k+n−1] : 0 ≤ k ≤ |F| − n },   n = 16, the all-00 and all-FF n-grams are dropped
      J(F_i, F_j) = |S_i ∩ S_j| / |S_i ∪ S_j|,       D_near(i, j) = 1 if J ≥ τ,  τ = 0.6
      MinHash k = 128:  Ĵ = (1/k) Σ_t 1[min π_t(S_i) = min π_t(S_j)], with LSH to filter the candidate pairs,
      then the exact J is recomputed for the candidate pairs (the error of Ĵ is about 1/√k ≈ 0.09).
  Step 3 · Filtering
      G = (V, E), (i, j) ∈ E ⇔ D(i, j) = 1; union-find: every connected component is one group, exactly one representative file is kept.
      Representative: BODMAS keeps the file with the earliest timestamp; ties or no timestamp (DikeDataset): the smallest SHA-256.
      Mixed-label groups (several classes in one group): not removed automatically, kept and flagged. Large groups (> 50 files): flagged for manual review.

Adjustments to run on ~25,000 files / ~30 GB (the formulas are unchanged, only the way they are computed; to be stated in the thesis):
  • Every 16-byte n-gram is stored as one 64-bit "fingerprint" (the two 8-byte halves mixed with splitmix64). Two different n-grams share a fingerprint
    with probability 2⁻⁶⁴, so J on fingerprints equals J on bytes (check_against_reference() compares with the reference code).
  • The default MinHash is the ONE-permutation variant (One Permutation Hashing; Li, Owen & Zhang, 2012): the fingerprints are spread over
    k = 128 bins, the minimum of bin t plays the role of min π_t. Same formula for Ĵ, about 100 times faster.
    The literal k-hash-function version: minhash="k_hashes" (slow, only for a few thousand files).
  • LSH: the k values are split into b bands × r rows; (b, r) is chosen so that a pair at the lowest threshold becomes a candidate with probability ≥ 98%.
  • J of the candidate pairs is computed in 3 tiers (25,000 files give ~3.6 million candidate pairs, the files cannot be re-read for every pair):
      (1) Broder's MOD-m sample (1997): every file keeps the n-grams whose fingerprint is divisible by m (m = 2^a, at most SAMPLE_SIZE values);
          J_sample = |T_i ∩ T_j| / |T_i ∪ T_j| is an unbiased estimate of J, standard error ≤ 0.5/√u (u = |T_i ∪ T_j|).
          Small files have m = 1, i.e. they keep the FULL n-gram set: a pair of two small files has J_sample = exact J.
          Pairs are visited by decreasing Ĵ; a pair whose two files are already certainly in the same group at the highest threshold is skipped (the group cannot change).
      (2) Pairs whose J_sample is at least Z_MARGIN standard errors away from every threshold: duplicate / not duplicate is already certain (error < 10⁻⁶).
      (3) Pairs with J_sample near a threshold: the EXACT J is computed on the full n-gram sets, unless the two files are already in the same group at that
          threshold (that edge would not change the group). So every near-threshold decision rests on the exact J.
"""
import hashlib
import os
import pathlib
import pickle
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

N_GRAM = 16                  # n-gram length (bytes), after BitShred
THRESHOLD = 0.6              # τ: J ≥ 0.6 is a near-duplicate
SENSITIVITY_THRESHOLDS = (0.5, 0.7)  # extra runs for the sensitivity check (section 6 of the guideline)
K_MINHASH = 128              # number of values in the MinHash signature
LARGE_GROUP = 50             # a group with more than this many files is flagged "large group" for manual review
SAMPLE_SIZE = 8192           # maximum number of fingerprints in the MOD-m sample of a file
Z_MARGIN = 5                 # J_sample closer than Z_MARGIN standard errors to a threshold -> compute the exact J

_U64 = np.uint64
_MAX_U64 = np.iinfo(np.uint64).max
_M1, _M2, _GOLDEN = _U64(0xBF58476D1CE4E5B9), _U64(0x94D049BB133111EB), _U64(0x9E3779B97F4A7C15)
_CHUNK = 1 << 15             # n-grams per chunk (fits the CPU cache, so faster than larger chunks)


# =============================================== Step 1 · SHA-256 ===============================================
def sha256(b):
    """h_i = SHA-256(F_i): hashes the whole file (never opened as a program, never executed), returns the 64-character hex string."""
    return hashlib.sha256(np.ascontiguousarray(b)).hexdigest()


# ========================================== Step 2 · n-grams and Jaccard ==========================================
def _mix(z, tmp):
    """splitmix64: mixes the bits of a 64-bit number uniformly; a bijection (two different inputs never collide). In place."""
    np.right_shift(z, _U64(30), out=tmp); z ^= tmp; z *= _M1
    np.right_shift(z, _U64(27), out=tmp); z ^= tmp; z *= _M2
    np.right_shift(z, _U64(31), out=tmp); z ^= tmp
    return z


def _mask(n_bytes):
    return _U64(_MAX_U64) if n_bytes >= 8 else _U64((1 << (8 * n_bytes)) - 1)


def ngram_fingerprints(b, n=N_GRAM, chunk=_CHUNK):
    """Yields, chunk by chunk, the 64-bit fingerprints of every n-gram F[k..k+n−1], k = 0..|F|−n (n from 1 to 16), repeated n-grams included.
    An n-byte window = two 64-bit numbers (bytes 0–7 and 8–15, little-endian, surplus bytes masked), fingerprint = mix(lo XOR mix(hi))."""
    if not 1 <= n <= 16:
        raise ValueError("n must be between 1 and 16")
    L = len(b) - n + 1
    if L <= 0:
        return
    b = np.ascontiguousarray(b, np.uint8).ravel()
    m_lo, m_hi, add = _mask(min(n, 8)), _mask(max(n - 8, 0)), _GOLDEN + _U64(n)
    for d in range(0, L, chunk):
        m = min(chunk, L - d)
        seg = b[d:d + m + 16]
        if len(seg) < m + 16:                             # end of file: zero-pad so every window can be read (padding bytes are masked)
            seg = np.concatenate([seg, np.zeros(m + 16 - len(seg), np.uint8)])
        W = np.empty(m + 8, np.uint64)                    # W[k] = the 8 bytes starting at position k
        for o in range(8):
            W[o::8] = np.frombuffer(seg, "<u8", count=(m + 15 - o) // 8, offset=o)
        z = W[8:m + 8] & m_hi
        z += add
        tmp = np.empty_like(z)
        _mix(z, tmp)
        z ^= W[:m] & m_lo
        yield _mix(z, tmp)


def _skipped_fingerprints(n=N_GRAM):
    """Fingerprints of the 2 dropped n-grams: all 00 bytes and all FF bytes (padding regions of PE files inflate J artificially)."""
    return np.array([next(ngram_fingerprints(np.full(n, v, np.uint8), n))[0] for v in (0x00, 0xFF)], np.uint64)


def ngram_set(b, n=N_GRAM):
    """S(F, n): the n-gram set of a file (every window counted once), without the all-00 / all-FF n-grams. Sorted uint64 fingerprint array."""
    L = len(b) - n + 1
    if L <= 0:
        return np.zeros(0, np.uint64)
    x = np.empty(L, np.uint64)
    d = 0
    for z in ngram_fingerprints(b, n):
        x[d:d + len(z)] = z
        d += len(z)
    x.sort()
    new = np.empty(L, bool)
    new[0] = True
    np.not_equal(x[1:], x[:-1], out=new[1:])               # drop repeats: keep the elements that differ from their predecessor
    S = x[new]
    del x, new
    return S[~np.isin(S, _skipped_fingerprints(n))]


def _n_common(A, B):
    """|A ∩ B| of two sorted arrays without repeats."""
    if len(A) > len(B):
        A, B = B, A
    if len(A) == 0:
        return 0
    pos = np.searchsorted(B, A)
    np.minimum(pos, len(B) - 1, out=pos)
    return int(np.count_nonzero(B[pos] == A))


def jaccard(S_i, S_j):
    """J(F_i, F_j) = |S_i ∩ S_j| / |S_i ∪ S_j| (two sorted sets without repeats). Two empty sets: J = 1 (as in the reference code)."""
    if len(S_i) == 0 and len(S_j) == 0:
        return 1.0
    common = _n_common(S_i, S_j)
    return common / (len(S_i) + len(S_j) - common)


def ngrams_reference(data, n=N_GRAM):
    """Exactly the ngrams() function of the reference code in the guideline: the set of n-byte windows (Python bytes) minus all-00 / all-FF.
    Slow and memory-hungry: only for comparisons on small files."""
    b = bytes(data)
    return {b[k:k + n] for k in range(len(b) - n + 1)} - {bytes(n), b"\xff" * n}


def jaccard_reference(a, b):
    """Exactly the jaccard() function of the reference code."""
    return len(a & b) / len(a | b) if (a or b) else 1.0


def check_against_reference(byte_arrays, n=N_GRAM):
    """Compares the fast method (fingerprints) with the reference code on a few files: |S| and J of every pair must be equal.
    Returns a DataFrame, one row per pair: |S_i|, |S_j| and J by both methods."""
    S_ref = [ngrams_reference(b, n) for b in byte_arrays]
    S_fast = [ngram_set(np.frombuffer(bytes(b), np.uint8), n) for b in byte_arrays]
    rows = []
    for i in range(len(byte_arrays)):
        for j in range(i + 1, len(byte_arrays)):
            rows.append({"pair": f"{i}–{j}", "|S_i| reference": len(S_ref[i]), "|S_i| fast": len(S_fast[i]),
                         "|S_j| reference": len(S_ref[j]), "|S_j| fast": len(S_fast[j]),
                         "J reference": jaccard_reference(S_ref[i], S_ref[j]), "J fast": jaccard(S_fast[i], S_fast[j])})
    return pd.DataFrame(rows)


# ====================================== MinHash and MOD-m sample (1 read) ======================================
def _densify(sig):
    """Empty bins (very small files): take the value of the nearest filled bin to the right (circular) plus the distance × a constant
    (rotation densification, Shrivastava & Li, 2014). A file with no n-gram at all: unchanged."""
    empty = sig == _MAX_U64
    if not empty.any() or empty.all():
        return sig
    k = len(sig)
    pos = np.arange(k)
    filled = np.flatnonzero(~empty)
    src = filled[np.searchsorted(filled, pos) % len(filled)]
    return sig[src] + ((src - pos) % k).astype(np.uint64) * _GOLDEN


def _k_hash_coefficients(k, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2 ** 63, k, dtype=np.uint64) * _U64(2) + _U64(1), rng.integers(0, 2 ** 63, k, dtype=np.uint64)


def file_features(b, n=N_GRAM, k=K_MINHASH, minhash="one_permutation", sample_size=SAMPLE_SIZE):
    """Reads the fingerprints of a file once, returns (MinHash signature of k values, m, MOD-m sample T).
    • minhash="one_permutation": fingerprint x falls into bin t = x >> (64 − log₂k); signature[t] = the smallest x of bin t (plays the role of min π_t).
      For speed only the x near the start of a bin are considered (about 1,024 values expected per bin); an empty bin triggers a recount without the filter.
    • minhash="k_hashes": literal version, k hash functions π_t(x) = (a_t·x + b_t) mod 2⁶⁴, signature[t] = min π_t(x).
    • MOD-m sample (Broder, 1997): T = { x ∈ S : x mod m = 0 }, m = the smallest 2^a with |T| ≤ sample_size (small file: m = 1, T = S)."""
    if k & (k - 1):
        raise ValueError("k must be a power of 2 (e.g. 128)")
    skip = _skipped_fingerprints(n)
    n_bits = k.bit_length() - 1
    shift, bin_width = _U64(64 - n_bits), 1 << (64 - n_bits)
    sig = np.full(k, _MAX_U64, np.uint64)
    L = max(len(b) - n + 1, 0)
    m0 = 1
    while L > 16 * sample_size * m0:                        # sample about 16 times denser than needed, then thin out to fit sample_size
        m0 *= 2
    c = bin_width if L <= 1024 * k else bin_width * 1024 * k // L
    a, cc = _k_hash_coefficients(k) if minhash == "k_hashes" else (None, None)
    sample = []
    for z in ngram_fingerprints(b, n):
        sample.append(z[(z & _U64(m0 - 1)) == 0])
        if minhash == "k_hashes":
            z = z[(z != skip[0]) & (z != skip[1])]
            for d in range(0, len(z), 4096):
                np.minimum(sig, (a[:, None] * z[None, d:d + 4096] + cc[:, None]).min(axis=1), out=sig)
            continue
        zc = z[(z & _U64(bin_width - 1)) < _U64(c)] if c < bin_width else z
        zc = zc[(zc != skip[0]) & (zc != skip[1])]
        np.minimum.at(sig, (zc >> shift).astype(np.intp), zc)
    if minhash == "one_permutation" and c < bin_width and (sig == _MAX_U64).any():
        sig[:] = _MAX_U64                                   # rare: a bin is empty after the filter -> recount without the filter
        for z in ngram_fingerprints(b, n):
            z = z[(z != skip[0]) & (z != skip[1])]
            np.minimum.at(sig, (z >> shift).astype(np.intp), z)
    T = np.unique(np.concatenate(sample)) if sample else np.zeros(0, np.uint64)
    T = T[~np.isin(T, skip)]
    m = m0
    if m > 1 and len(T) < sample_size // 2:
        # highly repetitive file (number of distinct n-grams |S| ≪ number of windows): the m chosen from the file size is too sparse ->
        # estimate |S| ≈ |T|·m and resample more densely (one more fingerprint pass, only for these files)
        m = 1
        while max(len(T), 1) * m0 > sample_size * m:
            m *= 2
        sample = [np.unique(z[(z & _U64(m - 1)) == 0]) for z in ngram_fingerprints(b, n)]
        T = np.unique(np.concatenate(sample)) if sample else np.zeros(0, np.uint64)
        T = T[~np.isin(T, skip)]
    while len(T) > sample_size:
        m *= 2
        T = T[(T & _U64(m - 1)) == 0]
    return (_densify(sig) if minhash == "one_permutation" else sig), m, T


def minhash_signature(b, n=N_GRAM, k=K_MINHASH, minhash="one_permutation"):
    """Only the MinHash signature of one file."""
    return file_features(b, n, k, minhash)[0]


def estimate_J(sig_i, sig_j):
    """Ĵ = (1/k) Σ_t 1[sig_i[t] = sig_j[t]]. sig may be a matrix (one row per file): returns an array."""
    return np.mean(np.asarray(sig_i) == np.asarray(sig_j), axis=-1)


def estimate_J_pairs(signatures, pairs, batch=200_000):
    """Ĵ of every pair (i, j) of the array pairs (m × 2), computed in batches so that two m × k matrices of 64-bit numbers never exist at once
    (3.6 million pairs × 128 × 8 bytes × 2 ≈ 7 GB). Result equal to estimate_J(signatures[pairs[:, 0]], signatures[pairs[:, 1]])."""
    J = np.empty(len(pairs))
    for d in range(0, len(pairs), batch):
        c = pairs[d:d + batch]
        J[d:d + batch] = estimate_J(signatures[c[:, 0]], signatures[c[:, 1]])
    return J


def J_sample(T_i, m_i, T_j, m_j):
    """Broder's J_sample (1997): bring the two samples to the same m = max(m_i, m_j), then J_sample = |T_i ∩ T_j| / |T_i ∪ T_j|.
    Returns (J_sample, u = |T_i ∪ T_j|, exact?) — exact when m = 1 (the two samples are the two full n-gram sets)."""
    m = max(m_i, m_j)
    if m_i < m:
        T_i = T_i[(T_i & _U64(m - 1)) == 0]
    if m_j < m:
        T_j = T_j[(T_j & _U64(m - 1)) == 0]
    common = _n_common(T_i, T_j)
    u = len(T_i) + len(T_j) - common
    return (common / u if u else 1.0), u, m == 1


def read_bytes(path):
    return np.fromfile(path, dtype=np.uint8)


class _CacheStore:
    """Cache of the file-reading pass, written as many small chunks (about 1,000 files each) so that what was read survives a Colab interruption."""

    def __init__(self, folder, header):
        self.folder, self.header, self.data, self.pending = (pathlib.Path(folder) if folder else None), header, {}, {}
        if self.folder and self.folder.exists():
            for p in sorted(self.folder.glob("chunk_*.pkl")):
                with open(p, "rb") as f:
                    chunk = pickle.load(f)
                if chunk.get("header") == header:
                    self.data.update(chunk["files"])

    def add(self, key, value, chunk_size=1000):
        self.data[key] = value
        self.pending[key] = value
        if len(self.pending) >= chunk_size:
            self.write()

    def write(self):
        if not (self.folder and self.pending):
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        n = len(list(self.folder.glob("chunk_*.pkl")))
        tmp = self.folder / f"chunk_{n:05d}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"header": self.header, "files": self.pending}, f, protocol=5)
        os.replace(tmp, self.folder / f"chunk_{n:05d}.pkl")
        self.pending = {}


def read_features(table, cache_dir=None, n=N_GRAM, k=K_MINHASH, minhash="one_permutation", sample_size=SAMPLE_SIZE, n_threads=4,
                  report_every=2000):
    """Reads every file exactly once: SHA-256 (Step 1), MinHash signature and MOD-m sample (Step 2). table needs the columns path, label, filename,
    file_size. Cached by (label, filename, file size) in cache_dir. Returns a dict: sha (Series), signatures (len × k), m, T."""
    header = {"version": 2, "n": n, "k": k, "minhash": minhash, "sample_size": sample_size}
    store = _CacheStore(pathlib.Path(cache_dir) / f"read_files_n{n}_k{k}_{minhash}_m{sample_size}" if cache_dir else None, header)
    keys = list(zip(table.label, table.filename, table.file_size.astype(int)))

    def outdated(v):                                      # old cache entry, from before the resampling of highly repetitive files
        return len(v) < 5 and v[2] > 1 and len(v[3]) < sample_size // 2

    to_read = [i for i, key in enumerate(keys) if key not in store.data or outdated(store.data[key])]

    def one_file(i):
        b = read_bytes(table.path.iloc[i])
        return i, (sha256(b), *file_features(b, n, k, minhash, sample_size), 3)

    t0 = time.time()
    if to_read:
        print(f"Reading {len(to_read):,} files ({table.file_size.iloc[to_read].sum() / 2**30:.1f} GB), "
              f"{len(table) - len(to_read):,} files from the cache · {n_threads} threads", flush=True)
        with ThreadPoolExecutor(max(1, n_threads)) as ex:
            for count, (i, v) in enumerate(ex.map(one_file, to_read), 1):
                store.add(keys[i], v)
                if count % report_every == 0:
                    print(f"  {count:,}/{len(to_read):,} files · {time.time() - t0:.0f} s", flush=True)
        store.write()
    print(f"SHA-256 + MinHash + MOD-m sample: {len(table):,} files ({len(to_read):,} newly read) · {time.time() - t0:.0f} s")
    vals = [store.data[key] for key in keys]
    return {"sha": pd.Series([g[0] for g in vals], index=table.index, name="sha256"),
            "signatures": np.stack([g[1] for g in vals]) if vals else np.zeros((0, k), np.uint64),
            "m": np.array([g[2] for g in vals], np.int64), "T": [g[3] for g in vals]}


# ==================================================== LSH ====================================================
def candidate_probability(J, b, r):
    """Probability that two files with similarity J agree on at least one whole band (become a candidate pair): P(J) = 1 − (1 − J^r)^b."""
    return 1 - (1 - np.asarray(J, float) ** r) ** b


def choose_lsh_params(threshold, k=K_MINHASH, sensitivity=0.98):
    """(b, r): the largest r (fewest false candidates) such that a pair with J = threshold becomes a candidate with probability ≥ sensitivity."""
    for r in range(k, 0, -1):
        if candidate_probability(threshold, k // r, r) >= sensitivity:
            return k // r, r
    return k, 1


def candidate_pairs(signatures, b, r):
    """LSH: the signature is split into b bands of r values; two files identical on a whole band form a candidate pair.
    Returns an array (m, 2) of pairs (i, j), i < j, each pair once (i, j are row positions in signatures)."""
    n = len(signatures)
    codes = []
    for d in range(b):
        _, bucket = np.unique(signatures[:, d * r:(d + 1) * r], axis=0, return_inverse=True)
        bucket = bucket.ravel()
        order = np.argsort(bucket, kind="stable")
        bounds = np.flatnonzero(np.diff(bucket[order])) + 1
        for members in np.split(order, bounds):
            if len(members) > 1:
                members = np.sort(members)
                i, j = np.triu_indices(len(members), 1)
                codes.append(members[i].astype(np.int64) * n + members[j])
    if not codes:
        return np.zeros((0, 2), np.int64)
    codes = np.unique(np.concatenate(codes))
    return np.column_stack([codes // n, codes % n])


# ========================================== J of the candidate pairs ==========================================
class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.root(x), self.root(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)


def error_margin(u, z=Z_MARGIN):
    """Half-width of the "near threshold" zone of J_sample: z × 0.5/√u (0.5/√u is the largest standard error, at J = 0.5)."""
    return z * 0.5 / np.sqrt(np.maximum(u, 1))


def J_sample_pairs(pairs, T, m, J_est, labels, top_threshold, mixed_label="keep", z=Z_MARGIN, n_threads=4, batch=8192, report_every=500_000,
                   skip_connected=True):
    """Tier (1): J_sample, u and the exact flag of the candidate pairs, visited by decreasing Ĵ (MinHash), in parallel batches.
    skip_connected = True (union-find grouping): a pair whose two files are ALREADY in the same group at top_threshold through certain edges
    (J_sample − margin ≥ top_threshold) is skipped (J = NaN): that edge cannot change the groups at any threshold ≤ top_threshold.
    skip_connected = False (per-file rule, 2026-12-02): J is computed for EVERY candidate pair, because that rule needs every near-duplicate pair, not only
    the pairs that connect groups. mixed_label = "within_class": a cross-class pair is never an edge."""
    n_pairs = len(pairs)
    J, u, cx = np.full(n_pairs, np.nan), np.zeros(n_pairs, np.int64), np.zeros(n_pairs, bool)
    if n_pairs == 0:
        return J, u, cx
    consider = (labels[pairs[:, 0]] == labels[pairs[:, 1]]) if mixed_label == "within_class" else np.ones(n_pairs, bool)
    order = np.flatnonzero(consider)
    order = order[np.argsort(-np.asarray(J_est)[order], kind="stable")]
    uf = _UnionFind(int(pairs.max()) + 1)
    pair_list = pairs.tolist()

    def compute(part):
        return [(c, J_sample(T[pair_list[c][0]], m[pair_list[c][0]], T[pair_list[c][1]], m[pair_list[c][1]])) for c in part]

    t0, n_done, mark = time.time(), 0, report_every
    with ThreadPoolExecutor(max(1, n_threads)) as ex:
        for d in range(0, len(order), batch):
            todo = order[d:d + batch].tolist()
            if skip_connected:
                todo = [c for c in todo if uf.root(pair_list[c][0]) != uf.root(pair_list[c][1])]
            for res in ex.map(compute, [todo[t::max(1, n_threads)] for t in range(max(1, n_threads))]):
                for c, (Jc, uc, cxc) in res:
                    J[c], u[c], cx[c] = Jc, uc, cxc
            if skip_connected:
                for c in todo:
                    if J[c] - (0.0 if cx[c] else error_margin(u[c], z)) >= top_threshold:
                        uf.union(*pair_list[c])
            n_done += len(todo)
            if d + batch >= mark:
                print(f"  J_sample: visited {min(d + batch, len(order)):,}/{len(order):,} pairs, computed {n_done:,} · "
                      f"{time.time() - t0:.0f} s", flush=True)
                mark += report_every
    return J, u, cx


def exact_J_near_threshold(paths, sha, labels, est_n_grams, pairs, J_s, u, exact, thresholds, mixed_label="keep", n=N_GRAM,
                           z=Z_MARGIN, cache_file=None, memory_mb=2048, n_threads=4, skip_connected=True):
    """Tiers (2) + (3). For every threshold τ: the certain edges (J_sample ≥ τ + margin, or an exact J ≥ τ) join groups first;
    then the pairs near τ are visited by decreasing J_sample: two files already in the same group are skipped (the edge cannot change the group),
    otherwise the EXACT J is computed on the full n-gram sets. skip_connected = False (per-file rule, 2026-12-02): nothing is skipped, every
    near-threshold pair gets its exact J. mixed_label = "within_class": only same-class edges are considered (as in group_files).
    est_n_grams: estimated |S| per file (to pre-read in parallel within the RAM budget).
    Returns (final J of every pair, exact flags, statistics). The exact J values are cached in cache_file by SHA-256 pair."""
    paths, sha, labels = list(paths), list(sha), np.asarray(labels)
    sizes = np.asarray(est_n_grams, np.int64)
    J, cx = J_s.copy(), exact.copy()
    margin = np.where(cx, 0.0, error_margin(u, z))
    header = {"version": 1, "n": n}
    cache = {"header": header, "J": {}}
    if cache_file and pathlib.Path(cache_file).exists():
        with open(cache_file, "rb") as f:
            old = pickle.load(f)
        if old.get("header") == header:
            cache = old
    key = lambda i, j: (sha[i], sha[j]) if sha[i] <= sha[j] else (sha[j], sha[i])   # noqa: E731
    for c in np.flatnonzero(~cx):                          # exact J already known from a previous run
        val = cache["J"].get(key(*pairs[c]))
        if val is not None:
            J[c], cx[c], margin[c] = val, True, 0.0
    stats = {"candidate_pairs": len(pairs), "J_sample_computed": int((~np.isnan(J_s)).sum()),
             "exact_from_sample_small_files": int(exact.sum()), "near_threshold": 0,
             "exact_J_computed": 0, "skipped_same_group": 0, "file_reads": 0}
    same_label = labels[pairs[:, 0]] == labels[pairs[:, 1]] if len(pairs) else np.zeros(0, bool)
    consider = (same_label if mixed_label == "within_class" else np.ones(len(pairs), bool)) & ~np.isnan(J)   # NaN: skipped in tier 1
    sets, used, budget = OrderedDict(), [0], memory_mb * 2 ** 20

    def store_set(i, S):
        sets[i] = S
        used[0] += S.nbytes
        while used[0] > budget and len(sets) > 2:
            used[0] -= sets.popitem(last=False)[1].nbytes

    def get_set(i):
        if i in sets:
            sets.move_to_end(i)
            return sets[i]
        stats["file_reads"] += 1
        S = ngram_set(read_bytes(paths[i]), n)
        store_set(i, S)
        return S

    t0, n_new = time.time(), 0
    with ThreadPoolExecutor(max(1, n_threads)) as ex:
        for tau in sorted(thresholds, reverse=True):
            uf = _UnionFind(len(paths))
            for i, j in pairs[consider & (J - margin >= tau)]:
                uf.union(i, j)
            near = np.flatnonzero(consider & (np.abs(J - tau) < margin))
            near = near[np.argsort(-J[near], kind="stable")]
            stats["near_threshold"] += len(near)
            pos = 0
            while pos < len(near):
                batch = []                                # one batch of pairs still to compute; the missing sets are pre-read in parallel
                while pos < len(near) and len(batch) < 64:
                    c = near[pos]
                    pos += 1
                    if not cx[c] and (not skip_connected or uf.root(pairs[c, 0]) != uf.root(pairs[c, 1])):
                        batch.append(c)
                need, est = [], 0                         # an n-gram set ≤ 8 bytes per file byte; pre-read at most half the budget
                for x in dict.fromkeys(int(x) for c in batch for x in pairs[c] if x not in sets):
                    if est + 8 * sizes[x] <= budget // 2:
                        need.append(x)
                        est += 8 * int(sizes[x])
                for i, S in ex.map(lambda x: (x, ngram_set(read_bytes(paths[x]), n)), need):
                    stats["file_reads"] += 1
                    store_set(i, S)
                for c in batch:
                    i, j = int(pairs[c, 0]), int(pairs[c, 1])
                    if skip_connected and uf.root(i) == uf.root(j):
                        continue
                    if not cx[c]:
                        J[c] = jaccard(get_set(i), get_set(j))
                        cx[c], margin[c] = True, 0.0
                        cache["J"][key(i, j)] = float(J[c])
                        stats["exact_J_computed"] += 1
                        n_new += 1
                    if J[c] >= tau:
                        uf.union(i, j)
                if n_new and n_new % 500 < len(batch) and cache_file:
                    _write_pickle(cache, cache_file)
            stats["skipped_same_group"] += int((~cx[near]).sum())
            print(f"  τ = {tau}: {len(near):,} pairs near the threshold · exact J computed for {stats['exact_J_computed']:,} pairs · "
                  f"{time.time() - t0:.0f} s", flush=True)
    if n_new and cache_file:
        _write_pickle(cache, cache_file)
    stats["seconds"] = round(time.time() - t0, 1)
    return J, cx, stats


def _write_pickle(data, path):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=5)
    os.replace(tmp, path)


# ============================================== Step 3 · Filtering ==============================================
def _representative_key(table, sha, keep_rule):
    """Sort key used to pick the representative (the smallest is kept): (time, SHA-256). keep_rule = "earliest": earliest timestamp
    (the rule of the guideline); "latest": the newest. Files without a timestamp go last, then the smallest SHA-256."""
    ts = (pd.to_datetime(table.timestamp, utc=True) if "timestamp" in table
          else pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns, UTC]"))
    secs = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()     # NaT -> NaN
    if keep_rule == "latest":
        secs = -secs
    elif keep_rule != "earliest":
        raise ValueError("keep_rule must be 'earliest' or 'latest'")
    return pd.DataFrame({"ts": secs.fillna(np.inf).to_numpy(), "sha": sha.to_numpy()}, index=table.index)


def drop_sha_duplicates(table, sha, keep_rule="earliest"):
    """Step 1: groups the files by h_i; every group keeps 1 file (representative rule), the others are recorded with reason sha256.
    A hash carrying several classes keeps 1 file PER CLASS (so that Step 3 flags the mixed-label group instead of removing it).
    Returns a Series: removed file -> kept file with the same hash."""
    keys = _representative_key(table, sha, keep_rule).assign(label=table.label.to_numpy())
    dup = keys[sha.duplicated(keep=False).to_numpy()].sort_values(["sha", "label", "ts"], kind="stable")
    removed = {}
    for _, group in dup.groupby(["sha", "label"], sort=False):
        removed.update({i: group.index[0] for i in group.index[1:]})
    return pd.Series(removed, dtype=int)


def per_file_selection(result, e, keep_rule_order):
    """Per-file rule (2026-12-02, "policy C′"): the files are visited in the order keep_rule_order (row indices of result, earliest first);
    a file is REMOVED when it has a direct edge (J ≥ τ) to an already KEPT file of the SAME class (reason near_duplicate, witness = that file with the
    highest J); afterwards every kept file that has a direct edge to ANY file of ANOTHER class — kept or not — is removed too (reason label_conflict,
    witness = the other-class file with the highest J), so that one content never carries two labels. Groups (connected components) play no part.
    Returns (kept: bool Series, reason: str Series, witness_id: int Series = the witness, or the file itself when kept)."""
    label = result.label.to_dict()
    same, cross = {}, {}
    for i, j, J in zip(e.i.to_numpy(), e.j.to_numpy(), e.J.to_numpy()):
        i, j, J = int(i), int(j), float(J)
        d = same if label[i] == label[j] else cross
        d.setdefault(i, []).append((J, j))
        d.setdefault(j, []).append((J, i))
    kept, reason, witness = {}, {}, {}
    for i in keep_rule_order:
        hits = [(J, j) for J, j in same.get(i, ()) if kept.get(j, False)]
        if hits:
            kept[i], reason[i], witness[i] = False, "near_duplicate", max(hits)[1]
        else:
            kept[i], reason[i], witness[i] = True, "kept", i
    for i in keep_rule_order:
        if kept[i] and i in cross:
            kept[i], reason[i], witness[i] = False, "label_conflict", max(cross[i])[1]
    idx = result.index
    return (pd.Series([kept[i] for i in idx], index=idx), pd.Series([reason[i] for i in idx], index=idx),
            pd.Series([witness[i] for i in idx], index=idx, dtype=int))


def group_files(table, sha, edges, threshold, keep_rule="earliest", mixed_label="keep", large_group=LARGE_GROUP, drop_large_groups=True,
                sha_removed=None, method="union_find"):
    """Step 3: G = (V, E) with E = the pairs with J ≥ threshold (edges: columns i, j, J; i, j are ROW INDICES of table).
    method = "union_find" (the guideline): connected components are the groups; every group keeps one representative file. mixed_label = "keep": a mixed-label
    group is kept whole and flagged (per the guideline); "within_class": edges between two different classes are dropped (de-duplication inside each class only);
    "drop" (2026-11-25): a mixed-label group is removed entirely (no file kept, reason "mixed_label"), so that no near-duplicate pair with two labels remains.
    drop_large_groups = False: large groups are kept whole.
    method = "per_file" (2026-12-02, policy C′, see per_file_selection): no grouping; a file is removed when it is a near-duplicate of an already kept file of its
    class (visited earliest first), then every kept file that is a near-duplicate of a file of another class is removed as well. mixed_label is ignored. The group
    columns (group_id, group_size, mixed_label, large_group) are still computed over ALL edges, for information only; representative = the witness file.
    Needs edges computed for EVERY candidate pair (deduplicate(..., method="per_file")).
    Returns a DataFrame, one row per file: sha256, label, group_id, group_size, kept, reason, J_max, representative, mixed_label, large_group."""
    if method not in ("union_find", "per_file"):
        raise ValueError("method must be 'union_find' or 'per_file'")
    if sha_removed is None:
        sha_removed = drop_sha_duplicates(table, sha, keep_rule)
    remaining = table.index.difference(sha_removed.index)
    pos = pd.Series(np.arange(len(remaining)), index=remaining)
    e = edges[edges.J >= threshold]
    e = e[e.i.isin(remaining) & e.j.isin(remaining)]
    if method == "union_find" and mixed_label == "within_class":
        e = e[table.label.loc[e.i].to_numpy() == table.label.loc[e.j].to_numpy()]
    elif method == "union_find" and mixed_label not in ("keep", "drop"):
        raise ValueError("mixed_label must be 'keep', 'within_class' or 'drop'")
    a, b = pos.loc[e.i].to_numpy(), pos.loc[e.j].to_numpy()
    g = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(remaining), len(remaining)))
    _, comp = connected_components(g, directed=False)               # union-find: every connected component = 1 group

    jmax = pd.Series(0.0, index=remaining)
    if len(e):
        jm = pd.concat([pd.Series(e.J.to_numpy(), index=e.i.to_numpy()), pd.Series(e.J.to_numpy(), index=e.j.to_numpy())])
        jm = jm.groupby(level=0).max()
        jmax.loc[jm.index] = jm.to_numpy()

    keys = _representative_key(table.loc[remaining], sha.loc[remaining], keep_rule)
    result = pd.DataFrame({"filename": table.filename.loc[remaining], "label": table.label.loc[remaining], "sha256": sha.loc[remaining],
                           "group_tmp": comp, "ts": keys.ts, "J_max": jmax})
    result = result.sort_values(["group_tmp", "ts", "sha256"], kind="stable")
    by_group = result.groupby("group_tmp", sort=False)
    result["group_size"] = by_group.filename.transform("size")
    result["mixed_label"] = by_group.label.transform("nunique") > 1
    result["large_group"] = result.group_size > large_group
    if method == "per_file":
        order = result.sort_values(["ts", "sha256"], kind="stable").index.to_numpy()     # earliest first (keep_rule = "latest": newest first)
        kept, reason, witness = per_file_selection(result, e, order)
        result["representative_id"], result["kept"], result["reason"] = witness, kept, reason
    else:
        result["representative_id"] = result.index.to_series(index=result.index).groupby(result.group_tmp, sort=False).transform("first")
        dropped_mixed = result.mixed_label & (mixed_label == "drop")          # "drop": the whole mixed-label group is removed, no file kept
        keep_whole = (result.mixed_label & (mixed_label == "keep")) | (result.large_group & (not drop_large_groups))
        result["kept"] = ((result.index == result.representative_id) | keep_whole) & ~dropped_mixed
        result["reason"] = np.where(result.kept, "kept", np.where(dropped_mixed, "mixed_label", "jaccard"))

    if len(sha_removed):                                  # files removed at Step 1: same group as the kept file with the same hash
        g1 = result.loc[sha_removed.to_numpy()]
        extra = pd.DataFrame({"filename": table.filename.loc[sha_removed.index].to_numpy(), "label": table.label.loc[sha_removed.index].to_numpy(),
                              "sha256": sha.loc[sha_removed.index].to_numpy(), "group_tmp": g1.group_tmp.to_numpy(),
                              "ts": np.nan, "J_max": 1.0, "group_size": g1.group_size.to_numpy(),
                              "mixed_label": g1.mixed_label.to_numpy(), "large_group": g1.large_group.to_numpy(),
                              "representative_id": (sha_removed.to_numpy() if method == "per_file" else g1.representative_id.to_numpy()),
                              "kept": False, "reason": "sha256"},
                             index=sha_removed.index)
        result = pd.concat([result, extra])
        result["group_size"] = result.group_tmp.map(result.groupby("group_tmp").size())
        result["large_group"] = result.group_size > large_group

    result = result.loc[table.index]
    group_no = {g: n for n, g in enumerate(pd.unique(result.group_tmp))}           # group_id in table order
    result["group_id"] = result.group_tmp.map(group_no)
    result["representative"] = table.filename.loc[result.representative_id].to_numpy()
    result["timestamp"] = table.timestamp if "timestamp" in table else pd.NaT
    result["path"] = table.path
    out = result[["filename", "label", "sha256", "group_id", "group_size", "kept", "reason", "J_max", "representative", "representative_id",
                  "mixed_label", "large_group", "timestamp", "path"]]
    out.attrs["method"] = method
    return out


# ======================================== All 3 steps, report ========================================
def deduplicate(table, threshold=THRESHOLD, sensitivity_thresholds=SENSITIVITY_THRESHOLDS, n=N_GRAM, k=K_MINHASH, minhash="one_permutation",
                keep_rule="earliest", mixed_label="keep", large_group=LARGE_GROUP, drop_large_groups=True, cache_dir=None,
                n_threads=4, memory_mb=2048, sample_size=SAMPLE_SIZE, z=Z_MARGIN, lsh_sensitivity=0.98, method="union_find"):
    """Runs Steps 1 → 2 → 3 for every threshold in {threshold} ∪ sensitivity_thresholds (1 file-reading pass, 1 LSH pass).
    method = "union_find" (groups, one representative each; mixed_label decides the mixed-label groups) or "per_file" (policy C′ of 2026-12-02, see
    per_file_selection: J is then computed for every candidate pair, nothing is skipped, and mixed_label is ignored).
    Returns a dict: sha, signatures, pairs (candidates, row positions), edges (DataFrame i, j as row indices of table, J, J_sample,
    exact, J_minhash), stats, lsh = (b, r), results[τ] (DataFrame of group_files), sha_removed, method."""
    if method not in ("union_find", "per_file"):
        raise ValueError("method must be 'union_find' or 'per_file'")
    skip_connected = method == "union_find"
    if method == "per_file":
        mixed_label = "keep"                               # every pair is a candidate edge for the per-file rule (no class filter, no group policy)
    cache = pathlib.Path(cache_dir) if cache_dir else None
    thresholds = sorted({threshold, *sensitivity_thresholds})
    feats = read_features(table, cache, n, k, minhash, sample_size, n_threads)
    sha, signatures = feats["sha"], feats["signatures"]
    sha_removed = drop_sha_duplicates(table, sha, keep_rule)
    remaining = np.flatnonzero(~table.index.isin(sha_removed.index))
    print(f"Step 1 · SHA-256: {len(sha_removed):,} exact duplicates, {len(remaining):,} files left")

    b, r = choose_lsh_params(thresholds[0], k, lsh_sensitivity)
    t0 = time.time()
    pairs = candidate_pairs(signatures[remaining], b, r)
    pairs = remaining[pairs] if len(pairs) else pairs
    J_mh = estimate_J_pairs(signatures, pairs) if len(pairs) else np.zeros(0)
    print(f"Step 2 · MinHash + LSH {b} bands × {r} rows (P(candidate | J = {thresholds[0]}) = "
          f"{candidate_probability(thresholds[0], b, r):.3f}): {len(pairs):,} candidate pairs · {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    key = hashlib.sha256(("\n".join(sha) + f"|{n}|{k}|{minhash}|{sample_size}|{b}|{r}|{mixed_label}|{z}|{thresholds[-1]}|v3"
                          + ("" if skip_connected else "|all_pairs")).encode()).hexdigest()[:16]
    sample_file = cache / f"j_sample_{key}.npz" if cache else None
    if sample_file and sample_file.exists():             # same data, same parameters: reuse the J_sample already computed
        with np.load(sample_file) as f:
            J_s, u, cx = f["J"], f["u"], f["cx"]
        print(f"Step 2 · J_sample: from the cache {sample_file.name}")
    else:
        J_s, u, cx = J_sample_pairs(pairs, feats["T"], feats["m"], J_mh, table.label.to_numpy(), thresholds[-1], mixed_label, z, n_threads,
                                    skip_connected=skip_connected)
        if sample_file:
            sample_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(sample_file, J=J_s, u=u, cx=cx)
    print(f"Step 2 · J_sample (MOD-m): computed for {int((~np.isnan(J_s)).sum()):,}/{len(pairs):,} pairs ({int(cx.sum()):,} exact "
          f"because both files are small)" + ("; the rest skipped because the two files are certainly in the same group at J ≥ "
          f"{thresholds[-1]}" if skip_connected else "; nothing skipped (per-file rule)") + f" · {time.time() - t0:.0f} s", flush=True)
    est_n_grams = np.minimum(table.file_size.to_numpy(), np.array([len(t) for t in feats["T"]]) * feats["m"] * 1.3 + 4096)
    J, cx2, stats = exact_J_near_threshold(table.path, sha, table.label, est_n_grams, pairs, J_s, u, cx, thresholds, mixed_label, n,
                                           z, cache / f"jaccard_exact_n{n}.pkl" if cache else None, memory_mb, n_threads, skip_connected)
    print(f"Step 2 · exact J: {stats['exact_J_computed']:,} pairs near a threshold; {stats['skipped_same_group']:,} other near-threshold visits "
          f"skipped because the two files were already in the same group · {stats['seconds']:.0f} s")
    edges = pd.DataFrame({"i": table.index[pairs[:, 0]] if len(pairs) else [], "j": table.index[pairs[:, 1]] if len(pairs) else [],
                          "J": J, "J_sample": J_s, "exact": cx2, "J_minhash": J_mh})
    edges = edges[edges.J >= thresholds[0] - 0.1].reset_index(drop=True)      # keep the edges useful for the report (J ≥ 0.4)
    results = {t: group_files(table, sha, edges, t, keep_rule, mixed_label, large_group, drop_large_groups, sha_removed, method) for t in thresholds}
    for t in thresholds:
        res = results[t]
        print(f"Step 3 ({method}) · τ = {t}: kept {int(res.kept.sum()):,}/{len(res):,} files · {res.group_id.nunique():,} groups · removed: "
              + ", ".join(f"{reason} {n_:,}" for reason, n_ in res.reason[~res.kept].value_counts().items()))
    return {"sha": sha, "signatures": signatures, "pairs": pairs, "edges": edges, "stats": stats, "lsh": (b, r),
            "results": results, "threshold": threshold, "sha_removed": sha_removed, "method": method}


def sensitivity_table(table, results, threshold=THRESHOLD):
    """Report table of the guideline (section 6): per class: initial, removed by SHA-256, removed by J ≥ τ at every threshold, remaining at the main threshold."""
    classes = sorted(table.label.unique())
    cols = {"Initial": table.label.value_counts()}
    res0 = results[threshold]
    cols["Removed SHA-256"] = res0.label[res0.reason == "sha256"].value_counts()
    for t in sorted(results):
        res = results[t]
        cols[f"Removed J ≥ {t:g}"] = res.label[res.reason.isin(["jaccard", "near_duplicate"])].value_counts()   # near_duplicate: per-file rule
    if (res0.reason == "mixed_label").any():                      # mixed_label = "drop"
        cols["Removed mixed-label group"] = res0.label[res0.reason == "mixed_label"].value_counts()
    if (res0.reason == "label_conflict").any():                   # per-file rule: near-duplicate of a file of another class
        cols[f"Removed label conflict ({threshold:g})"] = res0.label[res0.reason == "label_conflict"].value_counts()
    cols[f"Remaining ({threshold:g})"] = res0.label[res0.kept].value_counts()
    out = pd.DataFrame(cols).reindex(classes).fillna(0).astype(int)
    out.loc["Total"] = out.sum()
    return out.rename_axis("Class")


def warnings(main_result, ratio=0.3):
    """Signs of a problematic threshold (section 6): a class losing more than 30% of its files, or mixed-label groups; plus the large groups."""
    res = main_result
    msgs = []
    removed_ratio = (~res.kept).groupby(res.label).mean()
    for label, v in removed_ratio[removed_ratio > ratio].items():
        msgs.append(f"Class {label} loses {v:.0%} of its files (> {ratio:.0%}): review the pairs of this class.")
    ml = res[res.mixed_label]
    ml_groups = ml.groupby("group_id")
    if getattr(res, "attrs", {}).get("method") == "per_file":
        n_conf = int((res.reason == "label_conflict").sum())
        msgs.append(f"Per-file rule: {int((res.reason == 'near_duplicate').sum()):,} files removed as near-duplicates of an earlier kept file of their class, "
                    f"{n_conf:,} kept candidates removed because a file of another class is a near-duplicate of them (label conflict); "
                    f"no pair with J ≥ τ remains among the kept files. The {ml_groups.ngroups} mixed-label groups ({len(ml):,} files) are listed for information only.")
    elif ml_groups.ngroups:
        if ml.kept.any():
            msgs.append(f"{ml_groups.ngroups} mixed-label groups ({len(ml):,} files) are kept whole and need manual review.")
        else:
            msgs.append(f"{ml_groups.ngroups} mixed-label groups ({len(ml):,} files) were removed entirely (mixed_label = 'drop'): "
                        f"no near-duplicate pair with two labels remains.")
    l_groups = res[res.large_group].groupby("group_id")
    if l_groups.ngroups:
        msgs.append(f"{l_groups.ngroups} large groups (> {LARGE_GROUP} files, {len(res[res.large_group]):,} files in total): review a few pairs before removing.")
    return msgs


def sample_removed_pairs(main_result, edges, threshold=THRESHOLD, n_pairs=30, seed=42):
    """Section 6, visual check: n_pairs random pairs (a file removed by jaccard / near_duplicate / label_conflict, the file with the highest J to it)."""
    res = main_result
    removed = res.index[res.reason.isin(["jaccard", "near_duplicate", "label_conflict"])]
    e = edges[edges.J >= threshold]
    both_ways = pd.concat([e[["i", "j", "J"]], e.rename(columns={"i": "j", "j": "i"})[["i", "j", "J"]]])
    both_ways = both_ways[both_ways.i.isin(removed)]
    best = both_ways.sort_values("J", ascending=False, kind="stable").drop_duplicates("i").sort_values("i")
    rng = np.random.default_rng(seed)
    chosen = best.iloc[rng.permutation(len(best))[:n_pairs]] if len(best) else best
    return chosen.reset_index(drop=True)


def dedup_table(main_result):
    """The CSV to save (section 4): one row per original file: sha256, label, group_id, kept (yes/no), reason, J_max (+ extra columns)."""
    res = main_result
    return pd.DataFrame({"file": res.filename, "sha256": res.sha256, "label": res.label, "group_id": res.group_id,
                         "kept": np.where(res.kept, "yes", "no"), "reason": res.reason, "J_max": res.J_max.round(4),
                         "representative": res.representative, "group_size": res.group_size, "mixed_label": res.mixed_label,
                         "large_group": res.large_group, "timestamp": res.timestamp, "path": res.path})


# ======================================== ② from the kept list of another run (no re-deduplication) ========================================
def result_from_list(table, keep_list, edges_file=None, threshold=THRESHOLD):
    """② NOT repeated: `keep_list` = the dedup_results.csv of ANOTHER RUN (e.g. BODMAS 8 classes) reduced to exactly the files of table (columns label, filename, sha256,
    group_id, group_size, mixed_label, large_group, J_max, representative, timestamp). Every file kept = True, reason = "kept_by_list"; group_id, group_size, mixed_label,
    large_group, J_max, representative are copied AS IS from that run (a mixed-label group there may include a class that no longer exists, e.g. trojan). `edges_file`
    (optional) = the jaccard_edges.csv of that run reduced to the pairs whose two files are both in table (file_i, label_i, file_j, label_j, J, exact, J_sample, J_minhash):
    for the report and the visual check of the near-duplicate pairs kept on both sides. Returns a dict with the same keys as deduplicate (signatures = None, empty pairs,
    lsh = (0, 0)). table must contain EXACTLY the files of keep_list (bodmas5, 2026-11-16)."""
    lst = pd.read_csv(keep_list, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required = {"label", "filename", "sha256", "group_id", "group_size", "mixed_label", "large_group", "J_max", "representative"}
    if not required <= set(lst.columns):
        raise ValueError(f"{keep_list}: missing columns {sorted(required - set(lst.columns))}")
    pos = {k: i for k, i in zip(zip(table.label, table.filename), table.index)}
    list_keys = list(zip(lst.label, lst.filename))
    missing = [k for k in list_keys if k not in pos]
    extra = sorted(set(pos) - set(list_keys))
    if missing or extra or len(lst) != len(table):
        raise ValueError(f"② from list: the ① table must contain exactly the files of {pathlib.Path(keep_list).name} ({len(lst):,} files, the table has {len(table):,}); "
                         f"missing {len(missing):,} (e.g. {missing[:2]}), extra {len(extra):,} (e.g. {extra[:2]})")
    d = lst.set_index(pd.Index([pos[k] for k in list_keys])).loc[table.index]
    rep_ids = [pos.get((l, t), i) for l, t, i in zip(d.label, d.representative, table.index)]    # representative no longer in table (e.g. trojan) → the file itself
    truthy = lambda c: d[c].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).to_numpy()       # noqa: E731
    result = pd.DataFrame({"filename": table.filename, "label": table.label, "sha256": d.sha256.to_numpy(), "group_id": d.group_id.astype(int).to_numpy(),
                           "group_size": d.group_size.astype(int).to_numpy(), "kept": True, "reason": "kept_by_list",
                           "J_max": pd.to_numeric(d.J_max, errors="coerce").fillna(0.0).to_numpy(), "representative": d.representative.to_numpy(), "representative_id": rep_ids,
                           "mixed_label": truthy("mixed_label"), "large_group": truthy("large_group"),
                           "timestamp": table.timestamp if "timestamp" in table else pd.NaT, "path": table.path}, index=table.index)
    cols = ["i", "j", "J", "J_sample", "exact", "J_minhash"]
    if edges_file and pathlib.Path(edges_file).is_file():
        c = pd.read_csv(edges_file, encoding="utf-8-sig", dtype={"file_i": str, "label_i": str, "file_j": str, "label_j": str})
        ki = [pos.get(k) for k in zip(c.label_i, c.file_i)]
        kj = [pos.get(k) for k in zip(c.label_j, c.file_j)]
        both = [x is not None and y is not None for x, y in zip(ki, kj)]
        edges = pd.DataFrame({"i": ki, "j": kj, "J": c.J.to_numpy(), "J_sample": c.J_sample.to_numpy(),
                              "exact": c.exact.astype(str).str.strip().str.lower().eq("true").to_numpy(), "J_minhash": c.J_minhash.to_numpy()})[both]
        edges = edges.astype({"i": int, "j": int, "J": float, "J_sample": float, "J_minhash": float}).reset_index(drop=True)
    else:
        edges = pd.DataFrame({k: pd.Series(dtype=(int if k in ("i", "j") else bool if k == "exact" else float)) for k in cols})
    n_edges = int((edges.J >= threshold).sum())
    print(f"Step ② from the list {pathlib.Path(keep_list).name}: all {len(result):,}/{len(result):,} files kept, NO re-deduplication (② results copied from that run: "
          f"{result.group_id.nunique():,} groups, {int(result.mixed_label.sum()):,} files that belonged to a mixed-label group) · {len(edges):,} pairs with a computed J among these files, "
          f"of which {n_edges:,} pairs with J ≥ {threshold:g} are kept on both sides", flush=True)
    return {"sha": result.sha256, "signatures": None, "pairs": np.zeros((0, 2), dtype=int), "edges": edges,
            "stats": {"from_list": pathlib.Path(keep_list).name, "n_files": int(len(result)), f"pairs J ≥ {threshold:g} both kept": n_edges},
            "lsh": (0, 0), "results": {threshold: result}, "threshold": threshold, "sha_removed": pd.Series(dtype=int)}


def kept_edges_table(table, edges, threshold=THRESHOLD):
    """Report of ② from a list: pairs with J ≥ threshold whose BOTH files are kept. Returns (pairs per class pair, per class: files kept, files with a kept neighbour, ratio)."""
    e = edges[edges.J >= threshold]
    li, lj = table.label.loc[e.i].to_numpy(), table.label.loc[e.j].to_numpy()
    pairs = pd.Series([" – ".join(sorted((a, b))) for a, b in zip(li, lj)], dtype=str).value_counts().rename("n_pairs").to_frame()
    pairs.index.name = f"class pair (J ≥ {threshold:g}, both kept)"
    with_nb = table.label.loc[pd.unique(np.concatenate([e.i.to_numpy(), e.j.to_numpy()]))].value_counts() if len(e) else pd.Series(dtype=int)
    per_class = pd.DataFrame({"n_kept": table.label.value_counts(), "n_with_kept_neighbour": with_nb}).fillna(0).astype(int).sort_index()
    per_class["ratio"] = (per_class.iloc[:, 1] / per_class.iloc[:, 0]).round(3)
    per_class.loc["Total"] = [int(per_class.iloc[:, 0].sum()), int(per_class.iloc[:, 1].sum()), round(per_class.iloc[:, 1].sum() / max(1, per_class.iloc[:, 0].sum()), 3)]
    return pairs, per_class


def sample_kept_pairs(edges, threshold=THRESHOLD, n_pairs=30, seed=42):
    """Visual check when ② comes from a list: n_pairs random pairs with J ≥ threshold whose both files are kept (columns i, j, J)."""
    e = edges[edges.J >= threshold][["i", "j", "J"]].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    return e.iloc[rng.permutation(len(e))[:n_pairs]].reset_index(drop=True) if len(e) else e
