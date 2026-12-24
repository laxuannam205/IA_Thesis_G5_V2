# -*- coding: utf-8 -*-
"""Inventory of the results on Drive: does every file the project promises to write exist, and which files are empty.

Used in cell 3 of the notebook: `print_inventory(RESULTS, RUN_NAME)`.
The expected file names below must stay in step with the names used by the writers (deepgray/stats.py, effv2b0/report.py,
effv2b0/training.py, effv2b0/hyperparameters.py).
"""
from pathlib import Path

import pandas as pd

from .utils import check_dataset_complete, scan_tree

# Stage 1: (name without extension, extensions)
_STAGE1 = [("source_scan_statistics", (".png", ".csv")), ("class_plan", (".png", ".csv")), ("image_conversion_status", (".csv",)),
           ("file_format_by_class", (".csv",)), ("image_statistics_by_class", (".png", ".csv")), ("rejection_reasons", (".csv",)),
           ("class_distribution_by_subset", (".png", ".csv")), ("comparison_with_paper_by_class", (".csv",)),
           ("comparison_with_paper_by_subset", (".csv",)), ("sample_images_per_class", (".png",)), ("stage1_parameters", (".csv", ".md")),
           ("final_checks", (".csv",)), ("stage1_report", (".md",))]
_STAGE1_PLAIN = ["report.json", "config.json"]
# Stage 2 (one seed)
_STAGE2 = [("stage2_hyperparameters", (".csv", ".md")), ("data_statistics", (".png", ".csv")), ("sample_images_train", (".png",)),
           ("backbone_summary", (".png", ".csv")), ("training_curves", (".png", ".csv")), ("validation_evaluation", (".csv",)),
           ("test_evaluation", (".png", ".csv")), ("table1_test_results", (".csv",)), ("f1_score_per_class_test", (".png",)),
           ("test_predictions", (".csv",)), ("training_config", (".json",)), ("stage2_report", (".md",))]
_STAGE2_MODEL = ["best_model.keras", "best_weights.weights.h5"]
_STAGE2_HISTORY = ["training_history.json"]
_STAGE2_MULTI_SEED = [("multi_seed_summary", (".png", ".csv")), ("multi_seed_report", (".md",))]


def _names(items):
    return [f"{n}{e}" for n, es in items for e in es]


def _stage1_files():
    return _names(_STAGE1) + _STAGE1_PLAIN


def _stage2_files():
    return _names(_STAGE2) + [f"{n}_confusion_matrix.csv" for n in ("validation_evaluation", "test_evaluation")]


def _expected_stage1():
    """Relative paths inside the stage1 folder."""
    return list(_stage1_files())


def _expected_stage2(seeds):
    """Relative paths inside the folder of one run. Multi-seed: the summary at the root, each seed has the full set in seed_<seed>/."""
    def one_seed(prefix):
        return [f"{prefix}{t}" for t in _stage2_files() + _STAGE2_MODEL + _STAGE2_HISTORY]

    if not seeds:
        return one_seed("") + ["file_list.csv", "COMPLETE.json"]
    names = _names(_STAGE2_MULTI_SEED)
    if len(seeds) < 2:   # the summary chart is only drawn when there are at least 2 seeds
        names = [t for t in names if t != "multi_seed_summary.png"]
    for sd in seeds:
        names += one_seed(f"seed_{sd}/")
    return names + ["file_list.csv", "COMPLETE.json"]


def inventory(results_dir, run_name=None, seeds=None, check_images=True):
    """Compare the results folder with the list of files that must exist.

    results_dir: the `Result_CollabV2B0andDeepGrayPaper` folder (on Drive). run_name: name of the Stage 2 run to check (None = skip
    Stage 2). seeds: list of seeds if it is a multi-seed run. check_images: whether to walk the whole output_stage1 and compare it with
    the manifest (on Drive: takes a few minutes).
    Returns a DataFrame (section, path, present, size_bytes): present=False means MISSING or EMPTY."""
    root = Path(results_dir)
    rows = []

    def add(section, folder, names):
        tree = scan_tree(folder)
        for rel in names:
            size = tree.get(rel, (None,))[0]
            rows.append({"section": section, "path": f"{Path(folder).relative_to(root).as_posix()}/{rel}",
                         "present": bool(size), "size_bytes": size or 0})

    stage1 = root / "stage1"
    add("Stage 1", stage1, _expected_stage1())
    out = stage1 / "output_stage1"
    add("Stage 1: output_stage1", out, ["dataset_manifest.csv", "class_index.json"])
    if check_images:
        passed, details = check_dataset_complete(out)
        rows.append({"section": "Stage 1: output_stage1", "path": f"stage1/output_stage1 ({details})", "present": passed, "size_bytes": 0})
    if run_name:
        add("Stage 2", root / "stage2" / run_name, _expected_stage2(seeds))
    return pd.DataFrame(rows)


def print_inventory(results_dir, run_name=None, seeds=None, check_images=True):
    """Run `inventory`, then print the conclusion: complete, or which files are missing. Returns the DataFrame of `inventory`."""
    table = inventory(results_dir, run_name, seeds, check_images)
    missing = table[~table["present"]]
    print(f"Compared {len(table):,} entries with the list of files that must exist in {results_dir}.")
    if missing.empty:
        print(f"✔ COMPLETE: every file exists and is not empty ({table['size_bytes'].sum() / 2**20:,.1f} MiB, images in output_stage1 not counted).")
    else:
        print(f"✘ MISSING or EMPTY: {len(missing)} entries (re-run the cell that produces them, then re-run this cell):")
        for section, path in zip(missing["section"], missing["path"]):
            print(f"   - [{section}] {path}")
    return table
