# -*- coding: utf-8 -*-
"""Tables and charts of Stage 1. Each function both DISPLAYS and SAVES (PNG + CSV) into ctx.results and returns the table of figures.

Wording follows the terminology of the DeepGray (Binary2Gray) paper: Data Selection, Data Augmentation, Table 1 (Accuracy / Precision /
Recall / F1 Score, Macro and Weighted averages); where the paper has no specific term, the standard machine-learning term is used.
"""
import matplotlib.pyplot as plt
import pandas as pd

from . import charts
from .config import (PAPER_PRE_COUNTS, PAPER_SPLIT_TOTALS, PAPER_TARGET_COUNTS, PAPER_TOTAL, SPLIT_NAMES, parameter_table)
from .splitting import MODE_TEXT, ROLES, leakage_stats, paper_match_report, split_mode
from .utils import load_png, markdown_table, save_json, write_parameters

SPLIT_LABELS = charts.SPLIT_LABELS
FORMAT_LABELS = {"PE_STANDARD": "PE (standard)", "PE_ABNORMAL": "PE (abnormal)", "OLE_STANDARD": "OLE (standard)", "UNSUPPORTED": "Unsupported"}


def _finish(ctx, fig, table, name, show=True):
    """Display the table + figure and save them into ctx.results (Result_CollabV2B0andDeepGrayPaper/stage1 after the notebook syncs it to Drive).

    show=False: the figure is still saved but not displayed; it is closed so that the notebook's inline backend does not draw it either."""
    if table is not None:
        charts.show_table(table)
    charts.save(fig, table, charts.ensure_dir(ctx.results), name)
    if fig is not None:
        if show:
            charts.show_figure(fig)
        else:
            plt.close(fig)


def scan_statistics(ctx, source_df):
    """Step 0: number of files by class x status, size, chart of valid / rejected files."""
    unlabeled = "(unlabeled)"
    df = source_df.assign(label=source_df["label"].fillna(unlabeled))
    table = df.pivot_table(index="label", columns="status", values="rel_path", aggfunc="count", fill_value=0)
    table["Total files"] = table.sum(axis=1)
    table["Size (GiB)"] = (df.groupby("label")["size_bytes"].sum() / 2 ** 30).round(3)
    ok = table["ok"] if "ok" in table else 0 * table["Total files"]
    labels, rejected = list(table.index), (table["Total files"] - ok)
    table.loc["TOTAL"] = table.sum()
    table[table.columns[:-1]] = table[table.columns[:-1]].astype(int)
    table.index.name, table.columns.name = "Class", "Status"
    with plt.rc_context(charts.STYLE):
        fig, ax = plt.subplots(figsize=(max(7.0, 1.2 * len(labels) + 2), 3.6))
        charts.bar_chart(ax, labels, {"Valid files (ok)": ok.values, "Rejected files": rejected.values}, stacked=True,
                         title="Number of scanned files per class", ylabel="Number of files")
    _finish(ctx, fig, table, "source_scan_statistics")
    return table


def class_plan(ctx, plan0_df):
    """Class plan (available/cap/used/target/extra/final) next to the paper's figures, with a chart of the original-sample distribution."""
    table = plan0_df.set_index("label")[["available", "cap", "used", "dropped", "target", "extra", "final", "ratio"]].copy()
    table.columns = ["Available", "Cap", "Used", "Dropped", "Target", "Extra (augmented)", "Final", "Augmentation ratio"]
    table["Paper: before balancing"] = [PAPER_PRE_COUNTS.get(c) for c in table.index]
    table["Paper: after balancing"] = [PAPER_TARGET_COUNTS.get(c) for c in table.index]
    table.index.name = "Class"
    with plt.rc_context(charts.STYLE):
        fig, ax = plt.subplots(figsize=(9, 3.4))
        charts.bar_chart(ax, list(table.index), {"Original samples found": table["Available"], "Original samples used (after cap)": table["Used"]},
                         title="Distribution of original samples before balancing", ylabel="Number of samples")
    _finish(ctx, fig, table, "class_plan")
    print(f"Paper total before balancing: {sum(PAPER_PRE_COUNTS.values()):,}  |  after balancing: {sum(PAPER_TARGET_COUNTS.values()):,}")
    return table


def image_statistics(ctx, images_df):
    """Steps 1-4: conversion status, per-class statistics (file size, W, H, number of PCA components), PE/OLE format, charts."""
    ok = images_df[images_df["status"] == "ok"].assign(pca_skipped=lambda d: d["pca_skipped"].astype(bool))
    status_table = images_df["status"].value_counts().rename("Number of files").to_frame()
    status_table.index.name = "Status"
    charts.show_table(status_table)
    failed = images_df[images_df["status"] != "ok"]
    if len(failed):
        print(f"⚠ {len(failed)} files did not become images (the run is not stopped; they will be dropped in Step 5):")
        charts.show_table(failed[["source_name", "label", "status", "error"]].head(20))
    table = ok.groupby("label").agg(**{
        "Number of images": ("source_id", "count"), "Median file size (KiB)": ("size_bytes", lambda s: round(s.median() / 1024, 1)),
        "Median width W": ("width", "median"), "Median height H": ("height", "median"),
        "Median PCA components k": ("pca_k", "median"), "PCA skipped": ("pca_skipped", "sum")})
    table.index.name = "Class"
    formats = ok.groupby(["label", "detected_format"]).size().unstack(fill_value=0).rename(columns=FORMAT_LABELS)
    formats.index.name, formats.columns.name = "Class", "Detected format"
    print(f"PCA skipped for {int(ok['pca_skipped'].sum())} images (H<2 or constant image); "
          f"smallest/largest k = {ok['pca_k'].min()} / {ok['pca_k'].max()}")
    charts.show_table(formats)
    labels = list(table.index)
    with plt.rc_context(charts.STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
        for ax, column, title, ylabel, log in (
                (axes[0], "size_bytes", "Binary file size per class", "KiB (log scale)", True),
                (axes[1], "pca_k", "Number of PCA components retained per class", "k", False)):
            data = [ok.loc[ok["label"] == c, column].dropna().astype(float).values / (1024 if log else 1) for c in labels]
            box = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                             medianprops={"color": charts.INK, "linewidth": 1.2})
            for p in box["boxes"]:
                p.set(facecolor=charts.SPLIT_COLORS["train"], alpha=0.85, edgecolor=charts.BACKGROUND)
            ax.set_xticks(range(1, len(labels) + 1), labels, rotation=25, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            if log:
                ax.set_yscale("log")
    folder = charts.ensure_dir(ctx.results)
    charts.save(None, status_table, folder, "image_conversion_status")
    charts.save(None, formats, folder, "file_format_by_class")
    _finish(ctx, fig, table, "image_statistics_by_class")
    return table


def rejection_reasons(ctx, rejected_df):
    """Step 5: number of rejected samples by reason x label. When no sample was rejected an empty table (header only) is still written, so that the
    results folder always holds the full set of files and a reader knows "no sample was rejected" rather than "a file is missing"."""
    if rejected_df.empty:
        print("Step 5 rejected no sample.")
        _finish(ctx, None, pd.DataFrame({"Total": pd.Series([], dtype=int)}, index=pd.Index([], name="Reason")), "rejection_reasons")
        return None
    table = rejected_df.assign(label=rejected_df["label_norm"].fillna("(no label)")).pivot_table(
        index="reason", columns="label", values="status", aggfunc="count", fill_value=0)
    table["Total"] = table.sum(axis=1)
    table.index.name, table.columns.name = "Reason", "Class"
    _finish(ctx, None, table, "rejection_reasons")
    return table


def split_statistics(ctx, final_df):
    """Steps 5-7: number of images by class x subset (original / augmented), comparison with the paper, leakage, two charts."""
    labels = [c for c in ctx.classes if c in set(final_df["label"])]
    originals = final_df[~final_df["is_augmented"]].groupby("label").size().reindex(labels, fill_value=0)
    total = final_df.groupby("label").size().reindex(labels, fill_value=0)
    by_subset = final_df.pivot_table(index="label", columns="split", values="id", aggfunc="count", fill_value=0)
    by_subset = by_subset.reindex(index=labels, columns=list(SPLIT_NAMES), fill_value=0)
    with plt.rc_context(charts.STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
        charts.bar_chart(axes[0], labels, {"Before balancing (original samples used)": originals,
                                           "After balancing (original + augmented)": total},
                         title="Class distribution before / after data balancing (cf. Figure 2)", ylabel="Number of images")
        charts.bar_chart(axes[1], labels, {SPLIT_LABELS[n]: by_subset[n] for n in SPLIT_NAMES}, stacked=True,
                         title="Number of images per class in each subset", ylabel="Number of images")
        fig.tight_layout()
    table = by_subset.copy()
    table["Total"] = table.sum(axis=1)
    table["of which augmented"] = final_df[final_df["is_augmented"]].groupby("label").size().reindex(table.index, fill_value=0)
    table.loc["TOTAL"] = table.sum()
    table = table.rename(columns=SPLIT_LABELS)
    table.index.name, table.columns.name = "Class", "Subset"
    _finish(ctx, fig, table, "class_distribution_by_subset")

    by_class_cmp = pd.DataFrame({"Paper (after balancing)": pd.Series(PAPER_TARGET_COUNTS).reindex(labels), "This work": total})
    by_class_cmp["Difference"] = by_class_cmp["This work"] - by_class_cmp["Paper (after balancing)"]
    sp = final_df["split"].value_counts().reindex(list(SPLIT_NAMES), fill_value=0).rename(index=SPLIT_LABELS)
    by_subset_cmp = pd.DataFrame({"Paper": pd.Series(PAPER_SPLIT_TOTALS).rename(index=SPLIT_LABELS), "This work": sp})
    by_subset_cmp.loc["Total"] = [PAPER_TOTAL, int(sp.sum())]
    by_subset_cmp["Difference"] = by_subset_cmp["This work"] - by_subset_cmp["Paper"]
    charts.show_table(by_class_cmp)
    charts.show_table(by_subset_cmp)
    folder = charts.ensure_dir(ctx.results)
    charts.save(None, by_class_cmp, folder, "comparison_with_paper_by_class")
    charts.save(None, by_subset_cmp, folder, "comparison_with_paper_by_subset")
    if ctx.cfg["PLAN_PRESET"] != "paper" or set(ctx.classes) != set(PAPER_TARGET_COUNTS):
        print("Note: the comparison with the paper is made only with the 'paper' preset and all 8 classes of the paper.")
    else:
        issues = paper_match_report(final_df)
        print("✔ MATCHES THE PAPER: 19,172 images = 11,501 / 3,835 / 3,836, with the exact number of images per class." if not issues
              else "✘ Does not match the paper: " + "; ".join(issues))
        if split_mode(ctx.cfg) == "A":
            print("   → Mode A: validation/test contain original images only, so the paper's figures cannot be reached (SPLIT_BEFORE_AUGMENT=False is required).")
    lk = leakage_stats(final_df)
    print(f"Leakage: {lk['leaked_images']:,}/{lk['eval_images']:,} validation/test images have their source file in the training set "
          f"(index {lk['index']:.2%}); {lk['sources_in_multiple_splits']:,} source files appear in more than one subset.")
    return table


def sample_images(ctx, final_df, show=True):
    """Grid of sample images: one column per class, top row = original image, bottom row = augmented image (or a second original if the class has none).

    Always saved as sample_images_per_class.png; show=False only skips displaying it in the notebook."""
    labels = [c for c in ctx.classes if c in set(final_df["label"])]
    with plt.rc_context(charts.STYLE):
        fig, axes = plt.subplots(2, len(labels), figsize=(1.9 * len(labels), 4.4), squeeze=False)
        for j, lab in enumerate(labels):
            g = final_df[(final_df["label"] == lab) & (final_df["split"] == "train")]
            originals, augmented = g[~g["is_augmented"]], g[g["is_augmented"]]
            chosen = [originals.iloc[0], augmented.iloc[0] if len(augmented) else (originals.iloc[1] if len(originals) > 1 else originals.iloc[0])]
            for i, r in enumerate(chosen):
                ax = axes[i][j]
                ax.imshow(load_png(ctx.out / r["png_path"]), cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                ax.set_title(lab if i == 0 else ("augmented" if r["is_augmented"] else "original"), fontsize=8,
                             color=charts.INK if i == 0 else charts.INK_SECONDARY)
        fig.suptitle("Sample images per class (training set): top row original, bottom row augmented", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
    _finish(ctx, fig, None, "sample_images_per_class", show=show)


def write_report(ctx, report, checks, split_table):
    """Write report.json, config.json, stage1_parameters.csv/md, final_checks.csv and stage1_report.md into ctx.results."""
    folder = charts.ensure_dir(ctx.results)
    save_json(report, folder / "report.json")
    save_json(ctx.cfg, folder / "config.json")
    write_parameters(parameter_table(ctx.cfg), folder, "stage1_parameters",
                     "Stage 1 parameters (Malware Binary -> grayscale image -> train/validation/test)")
    checks.to_csv(folder / "final_checks.csv", index=False, encoding="utf-8-sig")
    mode, lk = report["mode"], report["leakage"]
    pm = report["paper_match"]
    agreement = "exact match" if pm["exact"] else ("not matching: " if pm.get("comparable", True) else "") + "; ".join(pm["issues"])
    checks_md = checks.assign(Passed=checks["Passed"].map({True: "✔", False: "✘"})).set_index("Check")
    md = [
        "# Stage 1 Report: Malware Binary -> grayscale image 512x512 -> train/validation/test\n",
        f"- Timestamp: {report['created_at']} | seed {report['seed']}",
        f"- Mode: **{MODE_TEXT[mode]}** (Step 6: {ROLES[mode][0]}; Step 7: {ROLES[mode][1]})",
        f"- Total {report['counts']['images']:,} images = {report['counts']['originals']:,} original + {report['counts']['augmented']:,} augmented",
        f"- Leakage: {lk['leaked_images']:,}/{lk['eval_images']:,} validation/test images have their source file in the training set "
        f"(index {lk['index']:.2%}); {lk['sources_in_multiple_splits']:,} source files appear in more than one subset",
        "- Agreement with the paper's figures: " + agreement,
        "\n## Number of images per class and subset\n", markdown_table(split_table, 0),
        "\n![Class distribution](class_distribution_by_subset.png)\n\n![Sample images](sample_images_per_class.png)\n",
        "\n## Final checks\n", markdown_table(checks_md, 0),
        "\n## Differences from the paper\n"] + ([f"- {d}" for d in report["deviations_from_paper"]] or [
            "- (none: every choice that may differ from the paper is at the paper's default)"]) + [
        "\n## Warnings\n"] + ([f"- {w}" for w in report["warnings"]] or ["- (none)"]) + [
        "\n## Files in this folder\n",
        "- `output_stage1/`: the final dataset (`train/`, `val/`, `test/`, `dataset_manifest.csv`, `class_index.json`, `*_labels.csv`)",
        "- `stage1_parameters.md/.csv`: every parameter with its description; `config.json`: the values used; `report.json`: detailed figures",
        "- statistics and charts: the remaining `.csv` and `.png` files"]
    (folder / "stage1_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"✔ Stage 1 report written to {folder}")
