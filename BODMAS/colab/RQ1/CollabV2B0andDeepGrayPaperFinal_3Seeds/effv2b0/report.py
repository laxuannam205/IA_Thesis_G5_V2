# -*- coding: utf-8 -*-
"""Tables and charts to inspect the data, the backbone and the training results (used in the Colab notebook).

This module needs matplotlib and pandas as well (available on Colab), so it is NOT imported automatically by
`effv2b0`; use:  from effv2b0 import report   or   from effv2b0.report import ...

Every function both DISPLAYS and RETURNS the table of figures (pandas.DataFrame or dict) so that you can keep using it. Pass
`save_to="/content/drive/MyDrive/DoAn/Result_CollabV2B0andDeepGrayPaper/stage2"` to also save PNG and CSV files into that folder.

Wording follows the terminology of the DeepGray (Binary2Gray) paper: Table 1 (Accuracy / Precision / Recall / F1 Score, Macro and
Weighted averages); where the paper has no specific term, the standard machine-learning term is used.

Chart conventions (light mode only, card background #fcfcfb so that charts stay readable even when the notebook uses a dark theme):
- Colour by entity, fixed in every chart: train blue, val orange, test teal.
  The 3-slot palette was run through validate_palette.js (CVD, light region, even chroma all PASS). Teal
  has a contrast below 3:1 on a light background, so every chart comes with a table of its numbers and value labels.
- Thin strokes, solid hairline grid, 2px gaps between bars, the legend is always shown when there are 2 or more series.
- One y axis, never two.
"""
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .backbone import summarize_by_group
from .compat import count_params_split
from .config import SEED
from .data import SPLITS, list_data

# ---- Chart style shared with Stage 1 (defined once in deepgray/charts.py) --------------------
from deepgray.charts import (AXIS, BACKGROUND, BLUE_CMAP, INK, INK_MUTED, INK_SECONDARY, SPLIT_COLORS,  # noqa: E402
                             SPLIT_LABELS, add_title as _add_title, ensure_dir as _ensure_dir,
                             new_figure as _new_figure, save as _save, short_number as _short_number,
                             show_figure as _show_figure, show_table as _show_table, style_axes as _style_axes)

_METRIC_NAMES = {"loss": "Loss", "accuracy": "Accuracy", "macro_f1": "Macro-F1"}
_SPLIT_FILE = {"train": "train", "val": "validation", "test": "test"}   # split name used inside file names
_SUMMARY_ROWS = ("Macro avg", "Weighted avg")


# =====================================================================================
# Ready to use: data and backbone
# =====================================================================================
def data_statistics(data_dir=None, save_to=None):
    """Table and chart of the number of images per class and split (horizontal bars grouped by split).

    Returns:
        DataFrame: the index is the class name, columns Training/Validation/Test/Total/% of training set, the last row is TOTAL.
    """
    files, _ = list_data(data_dir)
    classes = list(files["train"])
    table = pd.DataFrame({s: [len(files[s][c]) for c in classes] for s in SPLITS}, index=pd.Index(classes, name="Class"))
    table["Total"] = table[list(SPLITS)].sum(axis=1)
    table["% of training set"] = (table["train"] / table["train"].sum() * 100).round(1)
    figures = table.copy()
    table.loc["TOTAL"] = [*table[list(SPLITS) + ["Total"]].sum(), 100.0]
    table[list(SPLITS) + ["Total"]] = table[list(SPLITS) + ["Total"]].astype(int)
    table = table.rename(columns=SPLIT_LABELS)

    n = figures["train"]
    ratio = n.max() / n.min()
    subtitle = ("The training set is balanced across classes" if ratio == 1 else
                f"Class imbalance in the training set: {n.idxmax()} has {ratio:.1f}x more images than {n.idxmin()}")
    thickness, positions = 0.22, np.arange(len(classes))
    fig, ax = _new_figure(9, 0.6 * len(classes) + 1.9)
    _style_axes(ax, "x")
    for j, s in enumerate(SPLITS):
        offset = (j - (len(SPLITS) - 1) / 2) * thickness
        ax.barh(positions + offset, figures[s].values, height=thickness, color=SPLIT_COLORS[s],
                edgecolor=BACKGROUND, linewidth=1.5, label=SPLIT_LABELS[s])
    for y, v in zip(positions, figures["train"].values):           # value labels only on the train bars
        ax.text(v + figures[list(SPLITS)].values.max() * 0.012, y - thickness, f"{v:,}", va="center",
                color=INK_SECONDARY, fontsize=8.5)
    ax.set_yticks(positions)
    ax.set_yticklabels(classes, color=INK_SECONDARY, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, figures[list(SPLITS)].values.max() * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(_short_number))
    ax.set_xlabel("Number of images", color=INK_MUTED, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=len(SPLITS), frameon=False,
              labelcolor=INK_SECONDARY, fontsize=9, handlelength=1, handleheight=1)
    _add_title(ax, "Number of images per class and subset", subtitle)
    _show_table(table)
    _save(fig, table, _ensure_dir(save_to), "data_statistics")
    _show_figure(fig)
    return table


def show_sample_images(data_dir=None, split="train", num_images=4, seed=SEED, save_to=None, show=True):
    """Grid of sample images: one row per class, `num_images` random images (fixed by the seed) per class.

    Images are displayed on a 0 to 255 gray scale (a colour image, if any, is converted to gray only for viewing).
    show=False: the figure is still saved (when `save_to` is given) but not displayed in the notebook.
    """
    files, _ = list_data(data_dir, tuple(dict.fromkeys(("train", split))))
    rng = random.Random(seed)
    classes = list(files["train"])
    fig, axes = plt.subplots(len(classes), num_images, figsize=(num_images * 2.0 + 0.9, len(classes) * 2.0),
                             facecolor=BACKGROUND, squeeze=False)
    for i, name in enumerate(classes):
        chosen = rng.sample(files[split][name], min(num_images, len(files[split][name])))
        for j in range(num_images):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j < len(chosen):
                a = tf.io.decode_image(tf.io.read_file(str(chosen[j])), channels=1,
                                       expand_animations=False).numpy()[..., 0]
                ax.imshow(a, cmap="gray", vmin=0, vmax=255)
            if j == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK_SECONDARY, fontsize=10,
                              labelpad=8)
    fig.suptitle(f"Sample images of each class ({split})", x=0.0, ha="left", color=INK, fontsize=12,
                 fontweight="bold")
    fig.subplots_adjust(wspace=0.03, hspace=0.03, top=0.95)
    _save(fig, None, _ensure_dir(save_to), f"sample_images_{_SPLIT_FILE[split]}")
    if show:
        _show_figure(fig)
    else:
        plt.close(fig)       # closed, otherwise the notebook's inline backend still draws it when the cell ends


def backbone_table(model, draw=True, save_to=None):
    """Table of the backbone structure by group and a chart of the parameters by group.

    The chart shows which group holds the most parameters, which helps choosing the unfreezing point for fine-tuning.
    Returns:
        DataFrame: the index is the group, columns Number of blocks, Output shape, Parameters.
    """
    rows = summarize_by_group(model)
    table = pd.DataFrame([{"Group": h["group"], "Number of blocks": h["num_blocks"] or "-",
                           "Output shape": str(h["output_shape"]), "Parameters": f"{h['params']:,}"}
                          for h in rows]).set_index("Group")
    total = model.count_params()
    trainable, non_trainable = count_params_split(model)
    table.loc["TOTAL"] = [sum(h["num_blocks"] for h in rows), "", f"{total:,}"]
    print(f"Model {model.name}: trainable={trainable:,} | non-trainable={non_trainable:,}")
    _show_table(table)
    fig = None
    if draw:
        with_params = [h for h in rows if h["params"] > 0]
        names = [h["group"] for h in with_params]
        values = np.array([h["params"] for h in with_params])
        largest = int(values.argmax())
        fig, ax = _new_figure(8, 0.5 * len(names) + 1.7)
        _style_axes(ax, "x")
        ax.barh(np.arange(len(names)), values, height=0.5, color=SPLIT_COLORS["train"], edgecolor=BACKGROUND,
                linewidth=1.5)
        for y, v in enumerate(values):
            ax.text(v + values.max() * 0.012, y, f"{v:,}", va="center", color=INK_SECONDARY, fontsize=9)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(names, color=INK_SECONDARY, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, values.max() * 1.18)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1e6:g}M" if v >= 1e6 else _short_number(v)))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Number of parameters", color=INK_MUTED, fontsize=9)
        _add_title(ax, "Backbone parameters per group",
                   f"{names[largest]} accounts for {values[largest] / values.sum():.0%} of all parameters")
    _save(fig, table, _ensure_dir(save_to), "backbone_summary")
    if fig is not None:
        _show_figure(fig)
    return table


# =====================================================================================
# Use after training: curves and evaluation
# =====================================================================================
def _get_history(h):
    return dict(h.history) if hasattr(h, "history") else dict(h)


def plot_training_curves(history, phase_names=None, save_to=None, file_name="training_curves"):
    """Plot the train/val curves of every metric in `history`, one panel per metric.

    Args:
        history: result of model.fit (or a history dict), or a list of consecutive fits
            (for example [history_phase1, history_phase2]); the epochs are joined together and there is a
            separator line between the phases.
        phase_names: name of each phase (default "Phase 1", ...).
        file_name: file name when saving (without extension).
    Returns:
        DataFrame: the index is the epoch (from 1), columns are every metric and its val_ version, named
        "Training <metric>" / "Validation <metric>". A metric that only has a val_ version (for example val_macro_f1)
        is still drawn, there is just no training line.
    The best val point is circled: the smallest for loss, the largest for metrics containing acc or f1.
    """
    histories = [_get_history(h) for h in (history if isinstance(history, (list, tuple)) else [history])]
    names = list(phase_names) if phase_names else [f"Phase {i + 1}" for i in range(len(histories))]
    if len(names) != len(histories):
        raise ValueError(f"phase_names has {len(names)} names but there are {len(histories)} phases.")
    metrics = []
    for h in histories:
        for k in h:
            base = k[4:] if k.startswith("val_") else k
            if base not in metrics:
                metrics.append(base)
    columns, boundaries = {}, []
    n_epochs = 0
    for h in histories:
        n = len(next(iter(h.values())))
        for k in metrics:
            columns.setdefault(k, []).extend(h.get(k, [np.nan] * n))
            columns.setdefault("val_" + k, []).extend(h.get("val_" + k, [np.nan] * n))
        boundaries.append(n_epochs)
        n_epochs += n
    table = pd.DataFrame(columns, index=pd.RangeIndex(1, n_epochs + 1, name="epoch"))

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.4 * len(metrics), 3.8), facecolor=BACKGROUND, squeeze=False)
    epoch = table.index.values
    for ax, k in zip(axes[0], metrics):
        _style_axes(ax, "y")
        for column, color, label in ((k, SPLIT_COLORS["train"], "train"), ("val_" + k, SPLIT_COLORS["val"], "val")):
            y = table[column].values.astype(float)
            if np.isnan(y).all():
                continue
            ax.plot(epoch, y, color=color, linewidth=1.6, solid_capstyle="round", label=SPLIT_LABELS[label])
            last = np.where(~np.isnan(y))[0][-1]
            ax.plot(epoch[last], y[last], "o", color=color, markersize=6, markeredgecolor=BACKGROUND, markeredgewidth=1.5)
        val = table["val_" + k].values.astype(float)
        x_note = "Epoch"
        if not np.isnan(val).all():
            best = np.nanargmin(val) if k == "loss" else (np.nanargmax(val) if ("acc" in k or "f1" in k) else None)
            if best is not None:   # circle the best point; the figures go into the axis label so that they do not overlap the line
                ax.plot(epoch[best], val[best], "o", markersize=9, markerfacecolor="none",
                        markeredgecolor=INK, markeredgewidth=1.2)
                x_note = f"Epoch   ·   best validation value (circled): epoch {epoch[best]}, {val[best]:.4g}"
        if len(histories) > 1:
            for i in range(1, len(histories)):
                ax.axvline(boundaries[i] + 0.5, color=AXIS, linewidth=0.8)
            y_top = ax.get_ylim()[1]
            for i, name in enumerate(names):
                ax.text(boundaries[i] + 1, y_top, name, color=INK_MUTED, fontsize=8, va="bottom")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))     # epochs are always integers
        ax.set_xlabel(x_note, color=INK_MUTED, fontsize=9)
        ax.set_title(_METRIC_NAMES.get(k, k.replace("_", " ").capitalize()), loc="left", color=INK,
                     fontsize=11, fontweight="bold", pad=22 if len(histories) > 1 else 10)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False,
                  labelcolor=INK_SECONDARY, fontsize=9, handlelength=1.5)
    fig.tight_layout()
    # column "loss" -> "Training Loss", "val_loss" -> "Validation Loss", ...
    table = table.rename(columns=lambda c: f"{SPLIT_LABELS['val'] if c.startswith('val_') else SPLIT_LABELS['train']} "
                                           f"{_METRIC_NAMES.get(c[4:] if c.startswith('val_') else c, c)}")
    table.index.name = "Epoch"
    _save(fig, table, _ensure_dir(save_to), file_name)
    _show_figure(fig)
    return table


def predict_on_dataset(model, ds):
    """Run model on a dataset (batched) and collect the true labels, predicted labels and probabilities.

    Use the val or test dataset (not shuffled). One-hot labels are converted back to integer labels.
    Returns:
        (y_true, y_pred, y_prob): numpy arrays (N,), (N,), (N, number of classes).
    """
    y_true, y_prob = [], []
    for batch in ds:
        x, y = batch[0], batch[1]        # drop the sample weights if the dataset has them (x, y, sample_weight)
        y = np.asarray(y)
        y_true.append(y.argmax(-1) if y.ndim == 2 else y)
        y_prob.append(np.asarray(model.predict_on_batch(x), dtype=np.float32))
    y_prob = np.concatenate(y_prob)
    return np.concatenate(y_true).astype(int), y_prob.argmax(1), y_prob


def compute_metrics(y_true, y_pred, num_classes):
    """Compute accuracy, per-class precision/recall/F1, macro-F1 and the confusion matrix with numpy.

    The results match scikit-learn (accuracy_score, precision_recall_fscore_support). A class with no true
    image or that is never predicted gets the value 0 (no division by 0). Macro-F1 is the mean F1 of ALL
    `num_classes` classes.

    Returns:
        dict: "confusion_matrix" (n x n, row = true, column = predicted), "precision", "recall", "f1", "support"
        (arrays of length n), "accuracy", "macro_f1".
    """
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} must have the same length.")
    if y_true.size == 0:
        raise ValueError("There are no samples to evaluate.")
    if y_true.min() < 0 or y_pred.min() < 0 or max(y_true.max(), y_pred.max()) >= num_classes:
        raise ValueError(f"Labels must lie in [0, {num_classes - 1}] according to class_names.")
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    row_sums, col_sums = cm.sum(1), cm.sum(0)
    precision = np.divide(tp, col_sums, out=np.zeros(num_classes), where=col_sums > 0)
    recall = np.divide(tp, row_sums, out=np.zeros(num_classes), where=row_sums > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(num_classes),
                   where=(precision + recall) > 0)
    return {"confusion_matrix": cm, "precision": precision, "recall": recall, "f1": f1, "support": row_sums,
            "accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean())}


def evaluate_predictions(y_true, y_pred, class_names, save_to=None, draw=True, file_name="test_evaluation"):
    """Table of per-class metrics (Precision, Recall, F1 Score) and the confusion matrix.

    The colour of the matrix is the row-normalized ratio (recall of the true class), the text in a cell is the number of images; a
    zero cell is left empty. Macro-F1 is the mean F1 of ALL the classes in class_names (a class with no true image counts as 0).

    Args:
        y_true, y_pred: integer labels of the same length.
        class_names: list of class names, index = label.
        file_name: base name when saving: <file_name>.png, <file_name>.csv and <file_name>_confusion_matrix.csv.
    Returns:
        dict: "accuracy", "macro_f1", "table" (per-class DataFrame, with Macro avg and Weighted avg rows),
        "confusion_matrix" (n x n array, row = true, column = predicted).
    """
    n = len(class_names)
    m = compute_metrics(y_true, y_pred, n)
    cm, support = m["confusion_matrix"], m["support"]
    precision, recall, f1 = m["precision"], m["recall"], m["f1"]
    acc, macro_f1 = m["accuracy"], m["macro_f1"]

    table = pd.DataFrame({"Precision": precision, "Recall": recall, "F1 Score": f1, "Support": support},
                         index=pd.Index(class_names, name="Class"))
    table.loc["Macro avg"] = [precision.mean(), recall.mean(), macro_f1, support.sum()]
    table.loc["Weighted avg"] = [(precision * support).sum() / support.sum(), (recall * support).sum() / support.sum(),
                                 (f1 * support).sum() / support.sum(), support.sum()]
    table["Support"] = table["Support"].astype(int)
    print(f"Accuracy = {acc:.4f} | macro-F1 = {macro_f1:.4f} | {cm.sum():,} images")
    _show_table(table.round(3))

    fig = None
    if draw:
        ratio = np.divide(cm, support[:, None], out=np.zeros((n, n)), where=support[:, None] > 0)
        fig, ax = _new_figure(0.62 * n + 3.6, 0.62 * n + 1.8)
        image = ax.imshow(ratio, cmap=BLUE_CMAP, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                if cm[i, j]:                                 # a zero cell is left empty
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=9,
                            color=BACKGROUND if ratio[i, j] > 0.55 else INK)
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(class_names, rotation=45, ha="right", color=INK_SECONDARY, fontsize=9)
        ax.set_yticklabels(class_names, color=INK_SECONDARY, fontsize=9)
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)     # 2px gap between cells
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color=BACKGROUND, linewidth=2)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Predicted label", color=INK_MUTED, fontsize=9)
        ax.set_ylabel("True label", color=INK_MUTED, fontsize=9)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(colors=AXIS, labelcolor=INK_SECONDARY, labelsize=8, length=0)
        colorbar.set_label("row-normalized (recall)", color=INK_MUTED, fontsize=8.5)
        _add_title(ax, "Confusion Matrix", f"accuracy {acc:.1%} | macro-F1 {macro_f1:.3f} | cell text = number of images")
    folder = _ensure_dir(save_to)
    _save(fig, table, folder, file_name)
    if folder is not None:
        pd.DataFrame(cm, index=pd.Index(class_names, name="true"), columns=list(class_names)).to_csv(
            folder / f"{file_name}_confusion_matrix.csv", encoding="utf-8-sig")
    if fig is not None:
        _show_figure(fig)
    return {"accuracy": float(acc), "macro_f1": float(macro_f1), "table": table, "confusion_matrix": cm}


def table1_results(results, model_name="EfficientNetV2B0", save_to=None, file_name="table1_test_results"):
    """Results table of ONE model in the layout of Table 1 of the paper.

    Two rows, Macro and Weighted; columns Accuracy (only written in the first row), Precision, Recall, F1 Score.
    Weighted Recall always equals Accuracy (a mathematical property).

    Args:
        results: dict returned by evaluate_predictions.
    Returns:
        DataFrame with index (Model, Average), values rounded to 4 digits.
    """
    t = results["table"]
    macro, weighted = t.loc["Macro avg"], t.loc["Weighted avg"]
    table = pd.DataFrame(
        {"Accuracy": [results["accuracy"], np.nan],
         "Precision": [macro["Precision"], weighted["Precision"]],
         "Recall": [macro["Recall"], weighted["Recall"]],
         "F1 Score": [macro["F1 Score"], weighted["F1 Score"]]},
        index=pd.MultiIndex.from_tuples([(model_name, "Macro"), (model_name, "Weighted")],
                                        names=["Model", "Average"])).astype(float).round(4)
    _show_table(table)
    _save(None, table, _ensure_dir(save_to), file_name)
    return table


def plot_f1_per_class(table, split_name="test", save_to=None, file_name=None):
    """Horizontal bars with the F1 of each class, a vertical line for macro-F1; the lowest class is named in the subtitle.

    Args:
        table: DataFrame `results["table"]` of evaluate_predictions (classes, then Macro avg, Weighted avg).
        split_name: "train", "val" or "test", only used to choose the colour and the title.
    """
    classes = [i for i in table.index if i not in _SUMMARY_ROWS]
    f1 = table.loc[classes, "F1 Score"].astype(float).values
    macro = float(table.loc["Macro avg", "F1 Score"])
    lowest = int(f1.argmin())
    fig, ax = _new_figure(8, 0.5 * len(classes) + 1.9)
    _style_axes(ax, "x")
    y = np.arange(len(classes))
    ax.barh(y, f1, height=0.5, color=SPLIT_COLORS[split_name], edgecolor=BACKGROUND, linewidth=1.5)
    for yy, v in zip(y, f1):
        ax.text(v + 0.012, yy, f"{v:.3f}", va="center", color=INK_SECONDARY, fontsize=9)
    ax.axvline(macro, color=INK_MUTED, linewidth=0.8)
    ax.text(macro, -0.75, f"macro-F1 {macro:.3f}", ha="center", va="center", color=INK_SECONDARY, fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(classes, color=INK_SECONDARY, fontsize=10)
    ax.set_ylim(len(classes) - 0.5, -1.1)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("F1", color=INK_MUTED, fontsize=9)
    _add_title(ax, f"F1 Score per class on the {split_name} set", f"lowest class: {classes[lowest]} ({f1[lowest]:.3f})")
    _save(fig, None, _ensure_dir(save_to), file_name or f"f1_score_per_class_{_SPLIT_FILE[split_name]}")
    _show_figure(fig)


def multi_seed_summary(results_list, seeds, save_to=None, file_name="multi_seed_summary"):
    """Combine the test results of several seeds: table per seed, mean, standard deviation (and a chart).

    Args:
        results_list: list of dicts returned by evaluate_predictions, one element per seed.
        seeds: list of the corresponding seeds.
    Returns:
        DataFrame: rows are each seed, then "Mean" and "Std. dev." (sample, ddof=1; left empty if there is only
        one seed). The chart is only drawn when there are at least 2 seeds.
    """
    if len(results_list) != len(seeds):
        raise ValueError(f"{len(results_list)} results but {len(seeds)} seeds.")
    rows = []
    for sd, res in zip(seeds, results_list):
        t = res["table"]
        rows.append({"Seed": sd, "Accuracy": res["accuracy"],
                     "Macro Precision": t.loc["Macro avg", "Precision"], "Macro Recall": t.loc["Macro avg", "Recall"],
                     "Macro F1 Score": t.loc["Macro avg", "F1 Score"],
                     "Weighted Precision": t.loc["Weighted avg", "Precision"],
                     "Weighted Recall": t.loc["Weighted avg", "Recall"], "Weighted F1 Score": t.loc["Weighted avg", "F1 Score"]})
    figures = pd.DataFrame(rows).set_index("Seed").astype(float)
    table = figures.copy()
    table.loc["Mean"] = figures.mean()
    table.loc["Std. dev."] = figures.std(ddof=1) if len(figures) > 1 else np.nan
    table = table.round(4)
    _show_table(table)
    fig = None
    if len(figures) > 1:
        shown_metrics = [("Accuracy", "Accuracy"), ("Macro F1 Score", "Macro-F1"), ("Weighted F1 Score", "Weighted-F1")]
        fig, ax = _new_figure(6.5, 3.8)
        _style_axes(ax, "y")
        n = len(figures)
        for i, (key, _name) in enumerate(shown_metrics):
            v = figures[key].values
            x = i + (np.arange(n) - (n - 1) / 2) * 0.06
            ax.plot([i, i], [v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1)], color=INK_MUTED, linewidth=1.2)
            ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=INK, linewidth=1.6)
            ax.plot(x, v, "o", color=SPLIT_COLORS["test"], markersize=6, markeredgecolor=BACKGROUND, markeredgewidth=1.5)
            ax.text(i + 0.27, v.mean(), f"{v.mean():.3f}", va="center", color=INK_SECONDARY, fontsize=9)
        ax.set_xticks(range(len(shown_metrics)))
        ax.set_xticklabels([t for _k, t in shown_metrics], color=INK_SECONDARY)
        ax.set_xlim(-0.5, len(shown_metrics) - 0.4)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("Score", color=INK_MUTED, fontsize=9)
        _add_title(ax, f"Test results over {n} seeds", "dots = individual seeds, horizontal bar = mean, vertical bar = ±1 standard deviation")
    _save(fig, table, _ensure_dir(save_to), file_name)
    if fig is not None:
        _show_figure(fig)
    return table
