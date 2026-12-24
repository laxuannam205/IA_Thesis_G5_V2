"""The 9 steps without a notebook (V2, 2026-12-09), in two parts:

    main machine   build_gray_images(cfg, out_dir, name)   ① list the files → ② de-duplication → ③ grayscale → ④ PCA + resize, then the image set is written
                                                           (images/<label>/*.png + image_table.csv + image_set.json + gray_images.zip); no TensorFlow needed
    Colab          run(cfg)                                reads that image set (cfg.gray_images_dir) → ⑤ split → ⑥ augmentation of the train split → ⑦ train
                                                           → ⑧ val → ⑨ test → results saved; the notebook does the same cell by cell

The classifier of ⑦ is picked by cfg.model (deepgray/classifier.py). Figures are saved as PNGs in <results_dir>/figures/."""
import hashlib
import pathlib

import numpy as np
import pandas as pd

from . import __variant__, __version__
from . import grayscale, balance, split, data, plots, save_results, pca, augment, dedup_memory, gray_input
from . import dedup as dd


def _show(table):
    print(table.to_string() if hasattr(table, "to_string") else table, flush=True)


def _timestamps_from_list(csv_file):
    """First-seen timestamps carried by a kept list (column timestamp): Series file name without extension (lower case) -> timestamp (UTC)."""
    lst = pd.read_csv(csv_file, encoding="utf-8-sig", usecols=["filename", "timestamp"], dtype=str)
    lst = lst[lst.timestamp.notna() & (lst.timestamp != "")]
    return pd.Series(pd.to_datetime(lst.timestamp, utc=True).to_numpy(), index=lst.filename.map(lambda t: pathlib.Path(t).stem.lower()).to_numpy())


# =====================================================================================================================
# Main machine: ① ② then ③ ④ -> grayscale image set
# =====================================================================================================================
def run_dedup(cfg, table=None, file_list=None):
    """Steps ① + ②. Returns (data table, result of deduplicate). cfg.keep_list: ① keeps exactly the files of that list and ② is NOT repeated (its results
    are copied from the list). file_list (CSV with label, filename): ① takes only these files, ② then runs in full on them."""
    if table is None:
        table = data.list_files(cfg.sources(), cfg.max_per_class, cfg.seed)
        if table.empty:
            raise SystemExit(f"No files in {cfg.data_dir}")
        if cfg.timestamp_file:
            timestamps = data.read_timestamps(cfg.timestamp_file)
        elif cfg.keep_list:
            timestamps = _timestamps_from_list(cfg.keep_list)             # the first-seen times recorded with the kept files
        else:
            timestamps = data.read_timestamps(None)
        table = data.sort_by_time(table, timestamps)
        table, _ = data.drop_files_by_list(table, cfg.drop_list)
        if file_list:
            table, _ = data.keep_files_by_list(table, file_list)
        if cfg.pe_filter:                                 # ① input filter (2026-12-02): only files with an MZ header and a PE signature go on
            table, non_pe = data.keep_pe_files(table)
            if cfg.results_dir and len(non_pe):
                pathlib.Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
                save_results._csv(non_pe, pathlib.Path(cfg.results_dir) / "non_pe_files.csv", index=False)
        if cfg.keep_list:                                 # keep exactly the files that passed ② in another run (② will not de-duplicate again)
            table, _ = data.keep_files_by_list(table, cfg.keep_list)
    print(f"① {len(table):,} files · {table.label.nunique()} classes · {table.file_size.sum() / 2**30:.1f} GB", flush=True)
    _show(data.summary(table))
    if cfg.keep_list:                                     # ② NOT repeated: copy the ② results of that run for exactly these files
        result = dd.result_from_list(table, cfg.keep_list, cfg.reference_edges, cfg.threshold)
    else:
        result = dedup_memory.deduplicate(table, cfg.dedup_memory_dir,       # decision memory of ②: the same input reuses the saved pairs (None = off)
                                          cfg.threshold, cfg.sensitivity_thresholds, cfg.n_gram, cfg.k_minhash, cfg.minhash, cfg.keep_rule,
                                          cfg.mixed_label, cfg.large_group, cfg.drop_large_groups, cfg.cache_dir, cfg.n_threads, cfg.memory_mb,
                                          method=cfg.dedup_method, input_fingerprint=cfg.input_fingerprint, cache_store=cfg.cache_store_dir)
        _show(dd.sensitivity_table(table, result["results"], cfg.threshold))
        for line in dd.warnings(result["results"][cfg.threshold]):
            print("⚠", line)
    if cfg.results_dir:
        print("Saved step ②:", save_results.save_dedup(cfg.results_dir, table, result), flush=True)
    return table, result


class _BuildStore(dict):
    """Images of step ④ for write_set: store[row index] = image built from the bytes of the file (③ → ④), nothing kept in RAM. When the ② results carry the
    SHA-256 of the content, the bytes read are compared with it first: a file that changed since step ② stops the build."""

    def __init__(self, table, variance, size, output="reconstruct"):
        super().__init__()
        self.table, self.variance, self.size, self.output, self.k = table, variance, size, output, {}

    def __missing__(self, i):
        r = self.table.loc[i]
        b = data.read_bytes(r.path)
        sha = hashlib.sha256(b.tobytes()).hexdigest()
        if isinstance(r.get("sha256"), str) and r.sha256 and sha != r.sha256.lower():
            raise ValueError(f"{r.path}: SHA-256 of the content {sha} differs from the one recorded at step ② ({r.sha256}); the file is not the one that was de-duplicated")
        a, self.k[i] = pca.build_image(b, self.variance, self.size, self.output)
        return a


def _build_one(job):
    """Worker of the parallel build: ③ → ④ for one file and its PNG written. job = (path, SHA-256 recorded at ②, variance, size, PNG path, relative name,
    output of step ④). Returns (relative name, recorded SHA-256, k)."""
    from PIL import Image
    path, recorded, variance, size, target, rel, output = job
    b = data.read_bytes(path)
    sha = hashlib.sha256(b.tobytes()).hexdigest()
    if recorded and sha != recorded.lower():
        raise ValueError(f"{path}: SHA-256 of the content {sha} differs from the one recorded at step ② ({recorded}); the file is not the one that was de-duplicated")
    a, k = pca.build_image(b, variance, size, output)
    pathlib.Path(target).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(a, np.uint8)).save(target)
    return rel, recorded, int(k)


def _build_parallel(clean, cfg, out_dir, workers, tag, report_every=500):
    """③ → ④ of every row of `clean` in `workers` processes (each with ONE linear-algebra thread: several multi-threaded processes slow each other down).
    The PNGs and _build_progress.csv are written exactly as gray_input.write_set does, so write_set then finds every image done and only writes the table,
    the card and the zip. An interrupted build resumes from that file (tag: gray_input.progress_tag, the parameters and library versions of this build)."""
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out = pathlib.Path(out_dir)
    progress = out / gray_input.PROGRESS
    done = gray_input.start_progress(out, tag)
    jobs = []
    for _, r in clean.iterrows():
        rel = gray_input.image_rel(r.label, r.filename)
        if not (rel in done and (out / rel).is_file()):
            jobs.append((r.path, r.sha256 if isinstance(r.get("sha256"), str) else "", cfg.variance, cfg.image_size, str(out / rel), rel, cfg.pca_output))
    print(f"  {len(clean) - len(jobs):,} images already written · {len(jobs):,} to build in {workers} processes", flush=True)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"                                # inherited by the worker processes
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, open(progress, "a", encoding="utf-8") as log:
        for n, f in enumerate(as_completed([ex.submit(_build_one, j) for j in jobs]), 1):
            rel, sha, k = f.result()
            log.write(f"{rel}\t{sha}\t{k}\n")
            log.flush()
            if report_every and (n % report_every == 0 or n == len(jobs)):
                print(f"  ③ ④ built and saved {n:,}/{len(jobs):,} images · {time.time() - t0:.0f} s", flush=True)


def build_gray_images(cfg, out_dir, name, title=None, input_files=None, dedup_rule=None, file_list=None, workers=1, shared_zip=None):
    """Main machine: ① → ④ for one dataset, then the grayscale image set is written to out_dir (gray_input.write_set).
    cfg: Config of ① → ④ (data_dir, classes, keep_list or the ② parameters, variance, image_size, pca_output); name: short name of the set (e.g. "bodmas8").
    input_files: number of ① files of the run the kept list comes from (recorded in the card; None = the files listed now).
    workers > 1: ③ ④ run in that many processes (same images, faster).
    shared_zip: None = the set gets its own <out_dir>/gray_images.zip; a path = the set is added as the folder <name>/ of that zip (anhxam.zip, the one
    input file of the notebook from 2026-12-10 on; the datasets already in it are kept). Returns the card."""
    table, result = run_dedup(cfg, file_list=file_list)
    main = result["results"][cfg.threshold]
    clean = table[main.kept.to_numpy()].copy()
    for c in ("sha256", "group_id", "group_size", "mixed_label", "large_group", "J_max", "representative"):
        clean[c] = main.loc[clean.index, c]
    clean["W"] = clean.file_size.map(grayscale.choose_width)
    clean["H"] = np.ceil(clean.file_size / clean.W).astype(int)
    n_input = int(input_files) if input_files is not None and cfg.keep_list else len(table)
    print(f"② {n_input:,} input files → {len(clean):,} kept · " + ", ".join(f"{l} {n:,}" for l, n in clean.label.value_counts().sort_index().items()), flush=True)
    step4 = pca.OUTPUTS[cfg.pca_output].format(variance=cfg.variance, size=cfg.image_size)
    print(f"③ ④ grayscale (1 byte = 1 pixel, width from the file size) → PCA {cfg.variance:.0%} of the variance → {cfg.image_size}×{cfg.image_size}, "
          f"{len(clean):,} files", flush=True)
    if cfg.pca_output != "reconstruct":
        print(f"④ output = {cfg.pca_output}: {step4}", flush=True)
    import PIL
    if int(PIL.__version__.split(".")[0]) >= 13 and cfg.pca_output == "reconstruct":
        print(f"⚠ Pillow {PIL.__version__}: the resize of step ④ gives images that differ by 1 gray level from those of Pillow 11.3.0 (the version of the earlier "
              "Colab runs) when the image is larger than the target size (measured with 13.0.0 on 2026-12-09). For the same images: pip install pillow==11.3.0",
              flush=True)
    card = {"title": title or name, "code": {"deepgray": __version__, "variant": __variant__},
            "steps": {"① Input files": n_input, f"② After de-duplication (J ≥ {cfg.threshold:g} is a near-duplicate)": int(len(clean))},
            "dedup": {"source": (f"kept list {pathlib.Path(cfg.keep_list).name}: the files that passed ② in the thesis run, ② not repeated" if cfg.keep_list
                                 else "computed by this build"), "rule": dedup_rule},
            "params": {k: getattr(cfg, k) for k in ("n_gram", "threshold", "k_minhash", "minhash", "keep_rule", "mixed_label", "dedup_method", "pe_filter",
                                                    "variance", "image_size")},
            "libraries": {"numpy": np.__version__, "pillow": PIL.__version__, "pandas": pd.__version__}}
    if cfg.pca_output != "reconstruct":                    # the sets of the thesis runs keep the card they always had
        card["params"]["pca_output"] = cfg.pca_output
        card["step4"] = step4
    if workers and workers > 1:
        _build_parallel(clean, cfg, out_dir, int(workers), gray_input.progress_tag(card))
    card = gray_input.write_set(out_dir, name, clean, _BuildStore(clean, cfg.variance, cfg.image_size, cfg.pca_output), card, shared_zip=shared_zip)
    out = pathlib.Path(out_dir)
    zip_file = pathlib.Path(shared_zip) if shared_zip else out / gray_input.ZIP
    print(f"Image set {name}: {card['n_images']:,} images in {out / 'images'} · {zip_file} {zip_file.stat().st_size / 2**20:,.0f} MB "
          f"(upload this file to Drive) · fingerprint {card['index_sha256'][:16]}…", flush=True)
    return card


# =====================================================================================================================
# Colab: grayscale image set -> ⑤ ⑥ -> ⑦ ⑧ ⑨
# =====================================================================================================================
def prepare(cfg, images_root, max_per_class=None, save_zip=False):
    """Steps ① → ④ are READ from the image set of cfg.gray_images_dir, then ⑤ split and ⑥ augmentation of the train split; the tree images/<split>/<label>/
    is written to images_root (local disk) and image_list.csv to cfg.results_dir. save_zip: also pack that tree into <results_dir>/images.zip.
    Returns a dict: card, table (① → ④), split, aug (image table of ⑦), aug_classes, funnel (Series), image_dir."""
    card = gray_input.read_card(cfg.gray_images_dir)
    table = gray_input.read_table(cfg.gray_images_dir, cfg.classes, max_per_class, cfg.seed)
    print(gray_input.describe(card), flush=True)
    counts = gray_input.step_counts(card, table)
    IMAGES = gray_input.GrayImages(table, cfg.image_size, keep=set())
    # ⑤ split 60 / 20 / 20 by time or at random (Config.split_method)
    split_table = split.split_dataset(table, cfg.split_ratio, cfg.seed, cfg.split_method)
    _show(split.image_counts(split_table))
    if cfg.split_method == "temporal":
        print("⑤ train older than val, val older than test:", split.check_split_order(split_table), flush=True)
    # ⑥ balancing by augmentation, train split only
    aug_classes = balance.families_to_augment(table, cfg.augment_threshold)
    IMAGES.keep = set(split_table.index[(split_table.split == "train") & split_table.label.isin(aug_classes)])
    aug_table = augment.augment_train(split_table, IMAGES, cfg.seed, cfg.augmentation, aug_classes, cfg.augment_cap)
    train = aug_table[aug_table.split == "train"]
    print(f"⑥ families augmented (< {cfg.augment_threshold} files): {aug_classes} · train {int((train.augmentation == '').sum()):,} originals → {len(train):,} images "
          f"· dropped as duplicates: {len(aug_table.attrs['augmentation']['skipped'])}", flush=True)
    if not cfg.results_dir:
        raise SystemExit("results_dir must be set (image_list.csv, the model and the results are written there)")
    aug_table["image_path"] = save_results.save_images(images_root, aug_table, IMAGES)
    aug_table["k"] = aug_table.source_image.map(IMAGES.k)
    save_results.save_image_list(cfg.results_dir, aug_table)
    funnel = pd.Series({**counts, "⑤ ↳ train": int((split_table.split == "train").sum()), "⑤ ↳ val": int((split_table.split == "val").sum()),
                        "⑤ ↳ test": int((split_table.split == "test").sum()),
                        f"⑥ Train after augmentation ({', '.join(aug_classes) or 'no family'} augmented)": len(train)}, name="images")
    if save_zip:
        z = save_results.save_images_zip(images_root, cfg.results_dir)
        print(f"Packed the {z['n_images']:,} PNGs into {cfg.results_dir}/{z['file']} ({z['bytes'] / 2**20:.0f} MB)", flush=True)
    return {"card": card, "table": table, "split": split_table, "aug": aug_table, "aug_classes": aug_classes, "funnel": funnel, "image_dir": str(images_root)}


def train_eval(cfg, image_dir, aug_table, funnel, fresh=True, extra=None, note="run_pipeline.py"):
    """Steps ⑦ → ⑨ on the PNGs of <image_dir>/images/ with the classifier of cfg.model, then the results are saved to cfg.results_dir."""
    from . import classifier, compat, evaluate          # TensorFlow is loaded only from here on
    plots.FIGURE_DIR = f"{cfg.results_dir}/figures"
    classes = sorted(aug_table.label.unique())
    compat.set_global_seed(cfg.seed)
    model, backbone = classifier.build(cfg, len(classes))
    compat.set_mixed_precision(cfg.mixed_precision)
    try:
        model, history = classifier.train(cfg, model, backbone, image_dir, classes, fresh)
    finally:
        compat.set_mixed_precision(False)
    plots.plot_history(history)
    split_results = {}
    for name in ("val", "test"):                          # ⑧ then ⑨
        part = aug_table[aug_table.split == name]
        probs = evaluate.predict(model, part, image_dir, cfg.batch, cfg.image_size, cfg.image_channels)
        split_results[name] = {**evaluate.evaluate(part, probs, classes, name), "index": part.index}
        _show(split_results[name]["per_class"])
        plots.plot_confusion_matrix(split_results[name]["cm"], classes, f"Confusion matrix on the {name} split")
    files = save_results.save_model_and_metrics(cfg.results_dir, cfg, model, aug_table, classes, split_results, history, funnel, extra=extra)
    print("Saved to", cfg.results_dir, ":", files, flush=True)
    save_results.save_done(cfg.results_dir, note)
    return {"model": model, "history": history, "val": split_results["val"], "test": split_results["test"]}


def run(cfg, images_root=None, max_per_class=None, fresh=True, extra=None, save_zip=False):
    """⑤ → ⑨ from the grayscale image set of cfg.gray_images_dir (① → ④ were run on the main machine). Returns a dict of tables and results."""
    images_root = images_root or pathlib.Path(cfg.results_dir) / "work"
    prep = prepare(cfg, images_root, max_per_class, save_zip)
    card = prep["card"]
    extra = {"gray_images": gray_input.card_summary(card), **(extra or {})}
    return {**prep, **train_eval(cfg, prep["image_dir"], prep["aug"], prep["funnel"], fresh, extra)}
