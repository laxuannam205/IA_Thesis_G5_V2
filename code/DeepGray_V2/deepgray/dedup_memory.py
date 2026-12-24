"""Step ② · Decision memory: the near-duplicate pairs of a de-duplication are computed once, saved, and reused by a later run of the SAME input.

Step ② decides which files go on by comparing every file with the others, so the decision belongs to a whole input (the exact set of files, their
classes and timestamps, and the rule), never to a single file. An image in the image memory table of ③ ④ therefore says nothing about ②: that table
is shared by every run and every rule. This memory keeps the ② decision itself, under a key that names its whole input:

  • the parameters that decide the result (τ and the sensitivity thresholds, n-gram length, MinHash size and kind, sample size, error margin, LSH
    sensitivity, keep rule, mixed-label policy, large-group policy, method "union_find" / "per_file");
  • a fingerprint of the code of dedup.py;
  • the input table after ①, row by row: row index, class, file name, file size, timestamp;
  • the SHA-256 of the CONTENT of every input file.

A later run whose key is identical reuses the saved pairs (i, j, J): the reading of the n-grams, MinHash + LSH and the Jaccard computation are
skipped. The filtering of Step 3 (group_files) is then run again on the saved pairs with the same function as a fresh run, and the files it keeps
are compared with those the saved run kept; any difference discards the memory and ② runs in full. Any other parameter, any edit of dedup.py, one
file more or less, another label or timestamp, or one changed byte gives another key: ② then runs in full, as before, and its decision is saved.

How "the same content" is established (2026-12-05, second change):
  • with an INPUT FINGERPRINT (Colab: the notebook gives the fingerprint of the index of the raw-data zip = name + size + CRC-32 of every entry, read by
    cell 0.1 without extracting anything): when the saved run recorded the same fingerprint, the content is taken as the same and no file is read; the
    SHA-256 values of the saved run are used. This rests on CRC-32 + size + name per file, which catches a replaced or damaged file but is not a
    cryptographic guarantee as SHA-256 is.
  • without one, or when it differs from the saved run: every input file is read once and its SHA-256 compared (the first behaviour). When they all
    match, the new fingerprint is added to the saved decision so that the next run of this source needs no reading.

Feature store (cache_store): the file-reading pass of a full ② run (SHA-256, MinHash signature and MOD-m sample of every file, cached by
dedup.read_features in cache_dir by class, file name and file size) is lost with the Colab session when cache_dir is on the local disk. With a
store folder on Drive the cache files are copied back before a full run and copied out after it, as whole files (about 1,000 input files per chunk):
a full ② run with another rule or threshold on the same files then reads nothing again. The cache keeps working on the local disk because the
exact-J cache file is rewritten many times during a run.

Layout (folder = Config.dedup_memory_dir; on Colab a folder of My Drive, so the memory survives the session):
    <folder>/<input key>/pairs.npz       candidate pairs, every pair with a J kept by deduplicate (i, j, J, J_sample, exact, J_minhash), SHA-256 per file
    <folder>/<input key>/decisions.csv   one row per input file at the main τ (file, sha256, label, kept, reason, …): for reading, not read back
    <folder>/<input key>/info.json       parameters, code fingerprint, content key, input fingerprints, kept files per threshold; written last
"""
import datetime
import hashlib
import inspect
import json
import os
import pathlib
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import dedup as dd

VERSION = 2
RESULT_PARAMETERS = ["threshold", "sensitivity_thresholds", "n", "k", "minhash", "keep_rule", "mixed_label", "large_group", "drop_large_groups",
                     "sample_size", "z", "lsh_sensitivity", "method"]      # arguments of dedup.deduplicate that decide its result
EDGE_COLUMNS = ["i", "j", "J", "J_sample", "exact", "J_minhash"]
REPORT_FILE = "dedup_memory.json"
_SIGNATURE = inspect.signature(dd.deduplicate)      # the arguments of a full ② run and their defaults


def code_fingerprint():
    """12 hex digits naming the code of dedup.py. Editing it (even a comment) changes the fingerprint, hence the key: an old decision is not reused."""
    return hashlib.sha256(inspect.getsource(dd).replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]


def parameters(args, kw):
    """The arguments of dedup.deduplicate that decide its result, with its defaults filled in (cache_dir, n_threads, memory_mb only change the speed)."""
    bound = _SIGNATURE.bind(None, *args, **kw)
    bound.apply_defaults()
    p = {name: bound.arguments[name] for name in RESULT_PARAMETERS}
    p["threshold"] = float(p["threshold"])
    p["sensitivity_thresholds"] = sorted(float(t) for t in p["sensitivity_thresholds"])
    return p


def input_key(table, params):
    """16 hex digits from the parameters, the code fingerprint and the input table (row index, class, file name, file size, timestamp). No file is
    read: this key only names the folder where a decision for this input would be; the content of the files is compared next."""
    stamp = table.timestamp.astype(str) if "timestamp" in table else [""] * len(table)
    rows = (f"{i}\t{label}\t{name}\t{int(size)}\t{t}" for i, label, name, size, t in zip(table.index, table.label, table.filename, table.file_size, stamp))
    text = f"v{VERSION}|" + json.dumps(params, sort_keys=True) + "|" + code_fingerprint() + "\n" + "\n".join(rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def content_key(key, sha):
    """The input key together with the SHA-256 of every file content, in table order."""
    return hashlib.sha256((key + "\n" + "\n".join(sha)).encode("utf-8")).hexdigest()


def hash_files(table, n_threads=4, report_every=5000):
    """SHA-256 of the content of every file of table (read as bytes, never executed). Returns a Series in table order, as dedup.read_features does."""
    t0, out = time.time(), []
    with ThreadPoolExecutor(max(1, n_threads)) as ex:
        for count, h in enumerate(ex.map(lambda p: dd.sha256(dd.read_bytes(p)), table.path), 1):
            out.append(h)
            if count % report_every == 0:
                print(f"  SHA-256 of {count:,}/{len(table):,} files · {time.time() - t0:.0f} s", flush=True)
    return pd.Series(out, index=table.index, name="sha256")


def _kept_digest(result):
    """Names the outcome of Step 3 at one threshold: which rows are kept and the reason of every row."""
    return hashlib.sha256(np.ascontiguousarray(result.kept.to_numpy(bool)).tobytes() + "|".join(result.reason).encode("utf-8")).hexdigest()[:16]


def _filter(table, sha, edges, params):
    """Step 3 on given pairs: exactly the last lines of dedup.deduplicate (same functions, same arguments)."""
    mixed = "keep" if params["method"] == "per_file" else params["mixed_label"]
    sha_removed = dd.drop_sha_duplicates(table, sha, params["keep_rule"])
    thresholds = sorted({params["threshold"], *params["sensitivity_thresholds"]})
    results = {t: dd.group_files(table, sha, edges, t, params["keep_rule"], mixed, params["large_group"], params["drop_large_groups"], sha_removed,
                                 params["method"]) for t in thresholds}
    return sha_removed, results


def _write_json(path, content):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def save(folder, table, result, params, key, input_fingerprint=None):
    """Writes the decision of a full ② run. info.json is written last: a folder without it is an unfinished write and is ignored."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "info.json").unlink(missing_ok=True)
    edges, pairs = result["edges"], np.asarray(result["pairs"], np.int64).reshape(-1, 2)
    arrays = {"i": np.asarray(edges.i, np.int64), "j": np.asarray(edges.j, np.int64), "J": np.asarray(edges.J, np.float64),
              "J_sample": np.asarray(edges.J_sample, np.float64), "exact": np.asarray(edges.exact, bool),
              "J_minhash": np.asarray(edges.J_minhash, np.float64), "pairs": pairs, "sha": np.array(list(result["sha"]), dtype="U64")}
    with open(folder / "pairs.tmp", "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(folder / "pairs.tmp", folder / "pairs.npz")
    main = result["results"][result["threshold"]]
    dd.dedup_table(main).drop(columns="path").to_csv(folder / "decisions.tmp", index=False, encoding="utf-8-sig")
    os.replace(folder / "decisions.tmp", folder / "decisions.csv")
    info = {"version": VERSION, "created": datetime.datetime.now().isoformat(timespec="seconds"), "input_key": key,
            "content_key": content_key(key, result["sha"]), "input_fingerprints": [input_fingerprint] if input_fingerprint else [],
            "code_fingerprint": code_fingerprint(), "parameters": params,
            "n_files": int(len(table)), "files_per_class": {str(c): int(n) for c, n in table.label.value_counts().sort_index().items()},
            "lsh": [int(x) for x in result["lsh"]], "n_candidate_pairs": int(len(pairs)), "n_pairs_saved": int(len(edges)),
            "stats": json.loads(json.dumps(result["stats"], default=float)),
            "kept": {repr(float(t)): {"n": int(r.kept.sum()), "digest": _kept_digest(r)} for t, r in result["results"].items()}}
    _write_json(folder / "info.json", info)
    return info


def load(folder, table, params, key, n_threads=4, input_fingerprint=None):
    """(result, info) when folder holds the decision of exactly this input, else (None, reason). With an input fingerprint the saved run also recorded,
    no file is read; otherwise every file is read once (SHA-256)."""
    folder = pathlib.Path(folder)
    if not (folder / "info.json").is_file():
        return None, "no decision saved for this input (parameters, code, file list)"
    try:
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, f"info.json cannot be read ({type(e).__name__})"
    if info.get("version") != VERSION or info.get("input_key") != key or info.get("parameters") != json.loads(json.dumps(params)) \
            or info.get("code_fingerprint") != code_fingerprint() or info.get("n_files") != len(table):
        return None, "the saved decision was made with another version, parameters or code"
    try:
        with np.load(folder / "pairs.npz", allow_pickle=False) as f:
            arrays = {name: f[name] for name in (*EDGE_COLUMNS, "pairs", "sha")}
        if len(arrays["sha"]) != len(table):
            raise ValueError("sha")
    except (OSError, ValueError, KeyError, IndexError, EOFError, zipfile.BadZipFile) as e:      # damaged or foreign file: never trusted, ② runs in full
        return None, f"pairs.npz cannot be read or used ({type(e).__name__})"
    t0 = time.time()
    by_fingerprint = bool(input_fingerprint) and input_fingerprint in (info.get("input_fingerprints") or [])
    if by_fingerprint:
        sha = pd.Series([str(s) for s in arrays["sha"]], index=table.index, name="sha256")
        how = (f"same {len(table):,} files: same file list and same fingerprint of the raw-data source as the saved run (name, size and CRC-32 of every entry; "
               f"no file read, the SHA-256 values of the saved run are used)")
    else:
        print(f"Step ② memory: a decision of {info['created']} exists for this file list and these parameters; reading the {len(table):,} files "
              f"({table.file_size.sum() / 2**30:.1f} GB) to compare their content (SHA-256) · {n_threads} threads", flush=True)
        sha = hash_files(table, n_threads)
        how = f"same {len(table):,} files (SHA-256 of every content compared in {time.time() - t0:.0f} s)"
    if content_key(key, sha) != info.get("content_key"):
        return None, (f"the content of at least one file differs from the saved run (SHA-256 compared in {time.time() - t0:.0f} s)" if not by_fingerprint
                      else "the saved SHA-256 values do not match the saved content key")
    try:
        edges = pd.DataFrame({name: arrays[name] for name in EDGE_COLUMNS})
        sha_removed, results = _filter(table, sha, edges, params)
    except (ValueError, KeyError, IndexError) as e:
        return None, f"pairs.npz cannot be read or used ({type(e).__name__})"
    saved = info.get("kept", {})
    for t, r in results.items():
        now = {"n": int(r.kept.sum()), "digest": _kept_digest(r)}
        if saved.get(repr(float(t))) != now:
            return None, f"the saved pairs do not give back the files the saved run kept at τ = {t} ({saved.get(repr(float(t)))} then, {now} now)"
    if input_fingerprint and not by_fingerprint:             # content proven by SHA-256: remember this source, so that its next run reads nothing
        info["input_fingerprints"] = [*(info.get("input_fingerprints") or []), input_fingerprint]
        try:
            _write_json(folder / "info.json", info)
        except OSError:
            pass
    print(f"Step ② memory: {how}, same parameters, same code → the {len(edges):,} pairs of the run of {info['created']} are reused; n-grams, "
          f"MinHash + LSH and the Jaccard computation are skipped. Step 3 run again on these pairs gives the same kept files at every threshold.", flush=True)
    for t, r in results.items():
        print(f"Step 3 ({params['method']}) · τ = {t}: kept {int(r.kept.sum()):,}/{len(r):,} files · {r.group_id.nunique():,} groups · removed: "
              + ", ".join(f"{reason} {n_:,}" for reason, n_ in r.reason[~r.kept].value_counts().items()))
    result = {"sha": sha, "signatures": None, "pairs": arrays["pairs"], "edges": edges, "stats": info["stats"], "lsh": tuple(info["lsh"]),
              "results": results, "threshold": params["threshold"], "sha_removed": sha_removed, "method": params["method"]}
    info["content_check"] = "source fingerprint (CRC-32)" if by_fingerprint else "SHA-256 of every file"
    return result, info


# ---------------------------------------------------------------- feature store (the cache of the file-reading pass, kept across sessions)
def sync_folder(source, dest, what=""):
    """Copies every file of source that dest does not have with the same size (whole files, .tmp then rename). Returns (files copied, bytes)."""
    source, dest = pathlib.Path(source), pathlib.Path(dest)
    if not source.is_dir():
        return 0, 0
    t0, n, n_bytes = time.time(), 0, 0
    for f in sorted(p for p in source.rglob("*") if p.is_file() and p.suffix != ".tmp"):
        target = dest / f.relative_to(source)
        size = f.stat().st_size
        if target.is_file() and target.stat().st_size == size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        shutil.copyfile(f, tmp)
        os.replace(tmp, target)
        n, n_bytes = n + 1, n_bytes + size
    if n:
        print(f"Step ② feature store: {n} file(s), {n_bytes / 2**20:.0f} MB {what} · {time.time() - t0:.0f} s", flush=True)
    return n, n_bytes


def _full_run(table, args, kw, cache_store):
    """dedup.deduplicate with the feature store around it: cache files copied back before, copied out after (also when the run is interrupted)."""
    cache_dir = _SIGNATURE.bind(None, *args, **kw).arguments.get("cache_dir")
    if not (cache_store and cache_dir):
        return dd.deduplicate(table, *args, **kw)
    try:
        sync_folder(cache_store, cache_dir, f"copied from {cache_store} to the step ② cache {cache_dir}")
    except OSError as e:
        print(f"⚠ Step ② feature store {cache_store} cannot be read ({type(e).__name__}: {e}); every file is read again", flush=True)
    try:
        return dd.deduplicate(table, *args, **kw)
    finally:
        try:
            sync_folder(cache_dir, cache_store, f"copied from the step ② cache to {cache_store}")
        except OSError as e:
            print(f"⚠ Step ② feature store {cache_store} cannot be written ({type(e).__name__}: {e}); the cache stays on the local disk only", flush=True)


def deduplicate(table, memory_dir, *args, input_fingerprint=None, cache_store=None, **kw):
    """dedup.deduplicate(table, *args, **kw) with the decision memory in memory_dir (None = off) and the feature store cache_store (None = off).
    input_fingerprint: see the module text (None = the content is always compared by SHA-256).
    The result has one more key, "memory": {"status": "reused" | "saved" | "off", "folder", "input_key", "created", "content_check", "reason"}."""
    if not memory_dir:
        result = _full_run(table, args, kw, cache_store)
        result["memory"] = {"status": "off"}
        return result
    params = parameters(args, kw)
    key = input_key(table, params)
    folder = pathlib.Path(memory_dir) / key
    n_threads = _SIGNATURE.bind(None, *args, **kw).arguments.get("n_threads", 4)
    result, info = load(folder, table, params, key, n_threads, input_fingerprint)
    if result is not None:
        result["memory"] = {"status": "reused", "folder": str(folder), "input_key": key, "created": info["created"], "content_check": info["content_check"]}
        return result
    print(f"Step ② memory: {folder} · {info} → step ② runs in full and its decision is saved", flush=True)
    result = _full_run(table, args, kw, cache_store)
    saved = save(folder, table, result, params, key, input_fingerprint)
    print(f"Step ② memory: decision saved ({saved['n_pairs_saved']:,} pairs, {saved['n_files']:,} files); a later run with the same files, parameters "
          f"and code reuses it", flush=True)
    result["memory"] = {"status": "saved", "folder": str(folder), "input_key": key, "created": saved["created"], "reason": info}
    return result


def save_report(result, results_dir):
    """Writes <results_dir>/dedup_memory.json: whether ② of this run was computed or reused, and from where."""
    if result.get("memory") is None:
        return None
    out = pathlib.Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_text(json.dumps(result["memory"], ensure_ascii=False, indent=1), encoding="utf-8")
    return out / REPORT_FILE
