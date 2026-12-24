"""PLOTTING functions (display only; the logic of the steps lives in the other modules).
By default the figures are shown inline in the notebook. Set plots.FIGURE_DIR = "folder" to save them as PNG files (command-line runs)."""
import pathlib
import re

import matplotlib.pyplot as plt
import numpy as np

GREEN, GRAY, RED = "#0F6E56", "#B4B2A9", "#D85A30"
SPLIT_COLORS = {"train": "#1D9E75", "val": "#EF9F27", "test": "#D85A30"}
SERIES_COLORS = ("#2A78D6", "#EB6834", "#1BAF7A", "#EDA100", "#E87BA4")   # blue, orange, teal, yellow, pink
COLOR_BEFORE, COLOR_AFTER = "#FFB000", "#F2304F"            # yellow = before, red = after
AUG_COLORS = {"original": "#1D9E75", "p4m rotation": "#FAC775", "p4m reflection": "#C9A0E8", "T1 horizontal flip": "#9FE1CB", "T1 vertical flip": "#5DCAA5", "T2 rotation": "#FAC775", "T1+T2 rotation": "#C9A0E8",
              "T3": "#F0997B", "vertical flip": GRAY}

FIGURE_DIR = None
_fig_no = [0]

plt.rcParams.update({"figure.dpi": 100, "font.size": 10, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def _finish(fig, name="figure"):
    """Shows the figure (notebook) or saves it as a PNG in FIGURE_DIR."""
    if FIGURE_DIR:
        _fig_no[0] += 1
        p = pathlib.Path(FIGURE_DIR)
        p.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w\-]+", "_", name)[:60]
        fig.savefig(p / f"{_fig_no[0]:02d}_{name}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def _fmt(n):
    return f"{int(n):,}"                              # 1592 -> 1,592


def short_name(path, max_len=26):
    """Shortened file name (a 64-character SHA-256 name -> 'abcd12…ef.exe')."""
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    if len(name) <= max_len:
        return name
    stem, dot, ext = name.rpartition(".")
    if not dot or len(ext) > 5:
        stem, ext = name, ""
    else:
        ext = "." + ext
    keep = max_len - len(ext) - 1
    return stem[:keep - 4] + "…" + stem[-4:] + ext


# ------------------------------------------------ images ------------------------------------------------
def _image_axes(ax, image, title, font_size=9):
    """One image, ALWAYS with its true width : height ratio (no stretching)."""
    h, w = image.shape[:2]
    ax.imshow(image, cmap=None if image.ndim == 3 else "gray", vmin=0, vmax=255, aspect="equal",
              interpolation="nearest" if max(h, w) <= 64 else "antialiased")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True), s.set_color("#888780")
    ax.set_title(title, fontsize=font_size)


def plot_image_grid(items, n_cols=8, cell=1.7, title=None):
    """items = [(title, image), ...] -> grid of thumbnails."""
    if not items:
        return
    n_cols = min(n_cols, len(items))
    n_rows = int(np.ceil(len(items) / n_cols))
    title_lines = max(td.count("\n") + 1 for td, _ in items)
    fig, axs = plt.subplots(n_rows, n_cols, squeeze=False, figsize=(cell * n_cols, (cell + 0.2 * title_lines) * n_rows + 0.3))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (td, a) in zip(axs.ravel(), items):
        ax.axis("on")
        _image_axes(ax, a, td, 8)
    if title:
        fig.suptitle(title, color=GREEN, fontweight="bold")
    plt.tight_layout()
    _finish(fig, title or "image_grid")


def plot_image_pairs(items, pairs_per_row=3, cell=1.9, title=None):
    """Visual check (step ②): items = [(left title, left image, right title, right image, J), ...];
    the two images of a pair sit side by side, J is written above the pair."""
    if not items:
        print("No pair to draw.")
        return
    n_rows = int(np.ceil(len(items) / pairs_per_row))
    H = (cell + 0.75) * n_rows + 0.5
    fig = plt.figure(figsize=(cell * 2 * pairs_per_row + 0.4 * (pairs_per_row - 1), H))
    grid = fig.add_gridspec(n_rows, pairs_per_row, wspace=0.12, hspace=0.55,
                            left=0.02, right=0.98, top=1 - 1.0 / H, bottom=0.1 / H)
    for n, (td1, a1, td2, a2, J) in enumerate(items):
        o = grid[n // pairs_per_row, n % pairs_per_row].subgridspec(1, 2, wspace=0.04)
        for c, (td, a) in enumerate([(td1, a1), (td2, a2)]):
            ax = fig.add_subplot(o[0, c])
            _image_axes(ax, a, td, 7)
        fig.text(np.mean([fig.axes[-2].get_position().x0, fig.axes[-1].get_position().x1]),
                 fig.axes[-1].get_position().y1 + 0.32 / H,
                 f"pair {n + 1} · J = {J:.3f}", ha="center", fontsize=9, color=GREEN, fontweight="bold")
    if title:
        fig.suptitle(title, color=GREEN, fontweight="bold", y=1 - 0.15 / H)
    _finish(fig, title or "image_pairs")


def plot_images_true_ratio(items, height=3.6, title=None, per_row=4):
    """Step ③: every grayscale image is drawn with the SAME HEIGHT on paper and its true width : height ratio,
    so a narrow-tall image looks narrow and tall as it really is. Axes show pixel counts (width on top, height on the left). per_row images per row."""
    if len(items) > per_row:
        for d in range(0, len(items), per_row):
            plot_images_true_ratio(items[d:d + per_row], height, title if d == 0 else None, per_row)
        return
    widths = [height * a.shape[1] / a.shape[0] for _, a in items]
    cells = [max(r, 1.9) for r in widths]              # every cell at least 1.9 inch wide so the text fits
    gap, margin, top, bottom = 0.45, 0.6, 1.05, 0.25
    W = margin * 2 + sum(cells) + gap * (len(items) - 1)
    H = top + height + bottom
    fig = plt.figure(figsize=(W, H))
    x = margin
    for (td, a), r, cj in zip(items, widths, cells):
        h, w = a.shape
        ax = fig.add_axes(((x + (cj - r) / 2) / W, bottom / H, r / W, height / H))
        ax.imshow(a, cmap="gray", vmin=0, vmax=255, extent=(0, w, h, 0), aspect="auto", interpolation="antialiased")
        ax.set_xticks([0, w]), ax.set_yticks([0, h])
        ax.xaxis.tick_top()
        ax.tick_params(labelsize=7, length=2, pad=1, colors="#5F5E5A")
        for s in ax.spines.values():
            s.set_visible(True), s.set_color("#888780")
        ax.set_title(td, fontsize=9, pad=14)
        x += cj + gap
    if title:
        fig.suptitle(title, y=1 - 0.12 / H, fontsize=10.5, color=GREEN)
    _finish(fig, title or "images_true_ratio")


def plot_variance_curve(ax, ratio, k, threshold):
    x = np.arange(1, len(ratio) + 1)
    ax.plot(x, ratio * 100, color=GREEN, lw=2)
    ax.axhline(threshold * 100, color=RED, ls="--", lw=1)
    ax.axvline(k, color="#EF9F27", ls="--", lw=1)
    ax.scatter([k], [ratio[k - 1] * 100], color="#EF9F27", zorder=3)
    ax.annotate(f"k = {k} components\nkeep {ratio[k - 1] * 100:.1f}% of the variance", (k, ratio[k - 1] * 100),
                xytext=(12, -38), textcoords="offset points", fontsize=9)
    ax.set_xlabel(f"number of principal components kept (at most {len(ratio)} = width W)")
    ax.set_ylabel("% cumulative variance")
    ax.set_ylim(min(50, ratio[0] * 100 - 5), 101)
    ax.set_xlim(0, len(ratio) + 1)


def plot_pca(original, after_pca, k, ratio, threshold, image_512):
    """Top row: original image, image after PCA, 512×512 image drawn at the SAME SCALE (1 pixel has the same length in all 3 panels).
    Bottom row: cumulative variance curve."""
    h, w = original.shape
    items = [(f"Original grayscale {w}×{h}", original), (f"After PCA (k = {k}/{w}), still {w}×{h}", after_pca),
             (f"Resized {image_512.shape[1]}×{image_512.shape[0]}", image_512)]
    cell = min(3.4 / max(a.shape[0] for _, a in items), 10.0 / sum(a.shape[1] for _, a in items))   # inch per pixel
    cells = [max(a.shape[1] * cell, 2.6) for _, a in items]
    img_height = max(a.shape[0] for _, a in items) * cell
    gap, top, middle, curve_height, bottom = 0.4, 0.75, 0.75, 2.4, 0.6
    W = max(12, 0.8 + sum(cells) + 2 * gap)
    H = top + img_height + middle + curve_height + bottom
    fig = plt.figure(figsize=(W, H))
    x = (W - sum(cells) - 2 * gap) / 2
    for (td, a), cj in zip(items, cells):
        hj, wj = a.shape[0] * cell, a.shape[1] * cell
        ax = fig.add_axes(((x + (cj - wj) / 2) / W, (H - top - hj) / H, wj / W, hj / H))
        ax.imshow(a, cmap="gray", vmin=0, vmax=255, extent=(0, a.shape[1], a.shape[0], 0), aspect="auto")
        ax.set_xticks([0, a.shape[1]]), ax.set_yticks([0, a.shape[0]])
        ax.tick_params(labelsize=7, length=2, pad=1, colors="#5F5E5A")
        ax.set_title(td, fontsize=10)
        x += cj + gap
    plot_variance_curve(fig.add_axes((0.75 / W, bottom / H, (W - 1.05) / W, curve_height / H)), ratio, k, threshold)
    fig.suptitle("3 images at the same scale: 1 pixel has the same length in all 3 panels · axis numbers = pixel counts",
                 y=1 - 0.15 / H, fontsize=10.5, color=GREEN)
    _finish(fig, "pca")


# ------------------------------------------- bar charts -------------------------------------------
def _grouped_bar_frame(fig, ax, classes, ceiling, xlabel, ylabel, title, yticks=None, legend_below=False):
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, max(ceiling, 1) * (1.12 if legend_below else 1.28))   # room for the legend in the top-right corner
    if yticks is not None:
        ax.set_yticks(yticks)
    else:
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.grid(True, ls="--", lw=0.6, color="#C8C8C8", zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
    if legend_below:                                      # many tall bars: legend below so it does not hide the numbers
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9, frameon=True)
    else:
        ax.legend(loc="upper right", fontsize=9, frameon=True)
    if title:
        ax.set_title(title, fontsize=13, pad=10)
    plt.tight_layout()
    _finish(fig, title or "grouped_bars")


def plot_removed(table, before, title=None, xlabel="Class (malware family)",
                 ylabel="% of the family's files removed (number on the bar = files)"):
    """Each family = one cluster of adjacent bars, each colour = one method / threshold. Height = % of the family's files removed (a family of 15,000 files
    and one of 200 can be compared), number on the bar = files removed. table: rows = classes, columns = methods; before: files per class."""
    classes = list(table.index)
    percent = 100 * table.div(before.reindex(classes), axis=0)
    x = np.arange(len(classes))
    k = table.shape[1]
    width = 0.84 / k
    fig, ax = plt.subplots(figsize=(max(12, 1.6 * len(classes) + 2), 6))
    for j, (col, colour) in enumerate(zip(table.columns, SERIES_COLORS)):
        v, pct = table[col].to_numpy(), percent[col].to_numpy()
        xj = x + (j - (k - 1) / 2) * width
        ax.bar(xj, pct, width=width, color=colour, zorder=2,
               label=f"{col}: {_fmt(v.sum())} files ({v.sum() / max(before.sum(), 1):.0%})")
        for xi, n, h in zip(xj, v, pct):
            ax.text(xi, h + 1, _fmt(n), ha="center", va="bottom", fontsize=7, color="#2C2C2A", rotation=90)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    _grouped_bar_frame(fig, ax, classes, 100, xlabel, ylabel, title, yticks=range(0, 101, 20), legend_below=True)


def _total_panel(ax, ylabel):
    """Right-hand panel of a before/after chart: the totals of all families, on their own y axis."""
    ax.set_xticks([0])
    ax.set_xticklabels(["Total\n(all families)"])
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.grid(True, axis="y", ls="--", lw=0.6, color="#C8C8C8", zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)


def plot_before_after(before, after, title=None, names=("Before de-duplication", "After de-duplication"),
                      ylabel="Files (each file = 1 image)", xlabel="Class (malware family)", show_total=True):
    """Two adjacent bars per family: yellow = BEFORE, red = AFTER. before, after: Series of files per class.
    show_total: a right-hand panel with the two totals (own y axis, so the families stay readable)."""
    classes = sorted(before.index)
    t = before.reindex(classes, fill_value=0).to_numpy()
    s = after.reindex(classes, fill_value=0).to_numpy()
    x = np.arange(len(classes))
    width = 0.3
    removed = t.sum() - s.sum()
    W = max(10, 1.2 * len(classes) + 2)
    if show_total:
        fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(W + 2.4, 5.6), gridspec_kw={"width_ratios": [W, 2.4]})
    else:
        fig, ax = plt.subplots(figsize=(W, 5.6))
    ax.bar(x - width / 2, t, width=width, color=COLOR_BEFORE, zorder=2, label=f"{names[0]} ({_fmt(t.sum())} files)")
    ax.bar(x + width / 2, s, width=width, color=COLOR_AFTER, zorder=2,
           label=f"{names[1]} ({_fmt(s.sum())} files, {_fmt(removed)} fewer = {removed / max(t.sum(), 1):.0%})")
    for xi, vt, vs in zip(x, t, s):
        ax.text(xi - width / 2, vt, _fmt(vt), ha="center", va="bottom", fontsize=8, color="#2C2C2A")
        ax.text(xi + width / 2, vs, _fmt(vs), ha="center", va="bottom", fontsize=8, color="#2C2C2A")
    if show_total:
        _total_panel(ax_t, ylabel)
        ax_t.bar([-0.2], [t.sum()], width=0.36, color=COLOR_BEFORE, zorder=2)
        ax_t.bar([0.2], [s.sum()], width=0.36, color=COLOR_AFTER, zorder=2)
        ax_t.text(-0.2, t.sum(), _fmt(t.sum()), ha="center", va="bottom", fontsize=8, color="#2C2C2A")
        ax_t.text(0.2, s.sum(), _fmt(s.sum()), ha="center", va="bottom", fontsize=8, color="#2C2C2A")
        ax_t.set_ylim(0, max(t.sum(), 1) * 1.28)
    _grouped_bar_frame(fig, ax, classes, t.max(), xlabel, ylabel, title)


def _split_stack(ax, x, row, width, light, min_label):
    """One bar stacked train / val / test (row = counts in SPLIT_COLORS order); light = the BEFORE bar (paler, hatched)."""
    bottom = 0
    for split, colour in SPLIT_COLORS.items():
        v = int(row.get(split, 0))
        ax.bar(x, v, width=width, bottom=bottom, color=colour, alpha=0.45 if light else 1.0, hatch="//" if light else None,
               edgecolor="white", lw=0.8, zorder=2)
        if v and v >= min_label:
            ax.text(x, bottom + v / 2, _fmt(v), ha="center", va="center", fontsize=7, color="#2C2C2A")
        bottom += v
    ax.text(x, bottom, _fmt(bottom), ha="center", va="bottom", fontsize=8, color="#2C2C2A", fontweight="bold")
    return bottom


def plot_split_before_after(before, after, title=None, names=("before ⑥", "after ⑥"),
                            ylabel="Images", xlabel="Class (malware family)"):
    """Step ⑥: two adjacent bars per family, BEFORE (pale, hatched) and AFTER augmentation (solid), each stacked train / val / test;
    a right-hand panel with the totals of all families (own y axis). before, after: tables rows = classes, columns = train / val / test."""
    import matplotlib.patches as mpatches
    classes = sorted(before.index)
    b = before.reindex(classes, fill_value=0)
    a = after.reindex(classes, fill_value=0)
    x = np.arange(len(classes))
    width = 0.36
    ceiling = max(b.sum(axis=1).max(), a.sum(axis=1).max(), 1)
    W = max(10, 1.3 * len(classes) + 2)
    fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(W + 2.6, 6.2), gridspec_kw={"width_ratios": [W, 2.6]})
    for xi, c in zip(x, classes):
        _split_stack(ax, xi - width / 2 - 0.02, b.loc[c], width, True, ceiling * 0.035)
        _split_stack(ax, xi + width / 2 + 0.02, a.loc[c], width, False, ceiling * 0.035)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_xlabel(xlabel + f"  ·  left bar = {names[0]}, right bar = {names[1]}", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, ceiling * 1.12)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.grid(True, axis="y", ls="--", lw=0.6, color="#C8C8C8", zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
    bt, at = b.sum(), a.sum()
    _total_panel(ax_t, ylabel)
    top_b = _split_stack(ax_t, -0.21, bt, 0.38, True, max(bt.sum(), at.sum()) * 0.035)
    top_a = _split_stack(ax_t, 0.21, at, 0.38, False, max(bt.sum(), at.sum()) * 0.035)
    ax_t.set_ylim(0, max(top_b, top_a, 1) * 1.12)
    handles = [mpatches.Patch(color=c, label=f"{s}: {_fmt(bt[s])} → {_fmt(at[s])}") for s, c in SPLIT_COLORS.items()]
    handles += [mpatches.Patch(facecolor="#888780", alpha=0.6, hatch="//", edgecolor="white", label=f"{names[0]}: {_fmt(bt.sum())} images"),
                mpatches.Patch(facecolor="#5F5E5A", label=f"{names[1]}: {_fmt(at.sum())} images")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=9, frameon=True)
    if title:
        ax.set_title(title, fontsize=13, pad=10)
    plt.tight_layout()
    _finish(fig, title or "split_before_after")


def plot_augment_threshold(counts, threshold, aug_classes, title=None, ylabel="Files after step ② (each file = 1 image)",
                           xlabel="Class (malware family)"):
    """Step ⑥: one bar per family (files), red = family augmented in the same step (fewer than `threshold` files), green = not augmented;
    horizontal line = threshold. counts: Series of files per class."""
    classes = sorted(counts.index)
    v = counts.reindex(classes).to_numpy()
    aug = np.isin(classes, list(aug_classes))
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(max(10, 1.2 * len(classes) + 2), 5.6))
    ax.bar(x[aug], v[aug], width=0.5, color=COLOR_AFTER, zorder=2, label=f"< {_fmt(threshold)} files → train images augmented ({aug.sum()} families)")
    ax.bar(x[~aug], v[~aug], width=0.5, color=GREEN, zorder=2, label=f"≥ {_fmt(threshold)} files → not augmented ({(~aug).sum()} families)")
    ax.axhline(threshold, color="#2C2C2A", ls="--", lw=1.2, zorder=3)
    ax.text(len(classes) - 0.5, threshold, f"threshold {_fmt(threshold)} files", ha="right", va="bottom", fontsize=9, color="#2C2C2A")
    for xi, vi in zip(x, v):
        ax.text(xi, vi, _fmt(vi), ha="center", va="bottom", fontsize=8, color="#2C2C2A")
    _grouped_bar_frame(fig, ax, classes, max(v.max(), threshold), xlabel, ylabel, title)   # the threshold line stays inside the axes (trial runs: every family below it)


def plot_stacked_bars(table, colours, title, ylabel="Images"):
    """table: rows = classes, columns = the stacked parts (e.g. train / val / test)."""
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(table) + 2.5), 4))
    bottom = np.zeros(len(table))
    for col in table.columns:
        v = table[col].to_numpy()
        ax.bar(range(len(table)), v, bottom=bottom, color=colours.get(col, GRAY), label=col, edgecolor="white", lw=1)
        for i, (b0, vi) in enumerate(zip(bottom, v)):
            if vi > 0:
                ax.text(i, b0 + vi / 2, _fmt(vi), ha="center", va="center", fontsize=8, color="#2C2C2A")
        bottom += v
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(table.index, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(bottom.max(), 1) * 1.12)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout()
    _finish(fig, title)


def plot_temporal_split(table, title=None):
    """Step ⑤: one row per class, one dot per file placed at its first-seen time, colour = split (every class whose files all have a timestamp, whether it was split by time or at random;
    a temporal split shows three blocks from left to right, a random split shows the three colours mixed)."""
    import matplotlib.dates as mdates
    classes = sorted(table.label.unique(), reverse=True)
    timed = table[table.groupby("label").timestamp.transform(lambda s: s.notna().all())]
    if timed.empty:
        print("No class has first-seen timestamps: nothing to draw.")
        return
    t = timed.timestamp.dt.tz_convert(None)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(classes) + 1.8))
    for split in ["train", "val", "test"]:
        sel = (timed.split == split).to_numpy()
        y = timed.label[sel].map({l: n for n, l in enumerate(classes)}).to_numpy() + rng.uniform(-0.28, 0.28, sel.sum())
        ax.scatter(t[sel], y, s=12, color=SPLIT_COLORS[split], alpha=0.8, lw=0, zorder=2, label=f"{split} ({_fmt(sel.sum())} files)")
    middle = t.min() + (t.max() - t.min()) / 2
    for n, l in enumerate(classes):
        if l not in set(timed.label):
            ax.text(middle, n, f"{l}: no first-seen timestamps → random split", ha="center", va="center",
                    fontsize=9, color="#5F5E5A", style="italic")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_ylim(-0.6, len(classes) - 0.4)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.set_xlabel("First seen (UTC)")
    ax.grid(True, axis="x", ls="--", lw=0.6, color="#C8C8C8", zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9, markerscale=2)
    if title:
        ax.set_title(title, fontsize=11)
    plt.tight_layout()
    _finish(fig, title or "temporal_split")


# --------------------------------------------- training ---------------------------------------------
def plot_history(history):
    """Step ⑦: loss and accuracy per epoch. history = list of dicts (loss, acc; optionally select_loss, select_acc, select_f1
    of the selection split, and phase) or the dict returned by cnn.train (keys history, select_split). Dotted vertical line = phase 1 / phase 2 boundary."""
    select_split = history.get("select_split") if isinstance(history, dict) else None
    selected_epoch = history.get("selected_epoch") if isinstance(history, dict) else None    # paper protocol (CNN–BiLSTM, CNN–Capsule): the last epoch
    rows = history["history"] if isinstance(history, dict) else history
    ep = np.arange(1, len(rows) + 1)
    has_select = any("select_f1" in r for r in rows)
    fig, axs = plt.subplots(1, 3 if has_select else 2, figsize=(16 if has_select else 11, 3.6))
    select_name = f"{select_split or 'selection'} split"
    get = lambda k: [r.get(k, np.nan) for r in rows]   # noqa: E731
    a1, a2 = axs[0], axs[1]
    a1.plot(ep, get("loss"), color=SERIES_COLORS[0], lw=2, marker="o", ms=4, label="train")
    a2.plot(ep, [100 * v for v in get("acc")], color=SERIES_COLORS[0], lw=2, marker="o", ms=4, label="train")
    if any("select_loss" in r for r in rows):
        a1.plot(ep, get("select_loss"), color=SERIES_COLORS[1], lw=2, marker="s", ms=4, label=select_name)
        a2.plot(ep, [100 * v for v in get("select_acc")], color=SERIES_COLORS[1], lw=2, marker="s", ms=4, label=select_name)
    a1.set_title("Loss (cross-entropy)"), a1.set_xlabel("epoch")
    a2.set_title("Accuracy"), a2.set_xlabel("epoch"), a2.set_ylabel("%"), a2.set_ylim(0, 102)
    if has_select:
        a3 = axs[2]
        f1 = get("select_f1")
        a3.plot(ep, [100 * v for v in f1], color=SERIES_COLORS[2], lw=2, marker="o", ms=4, label=select_name)
        best = int(selected_epoch) - 1 if selected_epoch else int(np.nanargmax(f1))
        a3.scatter([ep[best]], [100 * f1[best]], s=120, facecolors="none", edgecolors="#2C2C2A", zorder=3)
        a3.set_title(f"Macro-F1 on the {select_name} (monitored only; circle = last epoch = the model used)" if selected_epoch else
                     f"Macro-F1 on the {select_name} (circle = selected epoch)"), a3.set_xlabel("epoch"), a3.set_ylabel("%")
        a3.set_ylim(0, 102)
    bounds = [i for i in range(1, len(rows)) if rows[i].get("phase") != rows[i - 1].get("phase")]
    for a in axs:
        a.grid(True, ls="--", lw=0.6, color="#C8C8C8")
        for i in bounds:
            a.axvline(i + 0.5, color=GRAY, ls=":", lw=1.2)
        if bounds:
            y = a.get_ylim()[1]
            a.text(1, y, "phase 1", va="top", fontsize=8, color="#5F5E5A")
            a.text(bounds[0] + 1.5, y, "phase 2", va="top", fontsize=8, color="#5F5E5A")
        if len(a.get_legend_handles_labels()[0]) > 1:
            a.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    _finish(fig, "train_history")


def plot_confusion_matrix(cm, classes, title):
    """Rows = true class, columns = predicted class; cells show the number of images, colour = share within the row."""
    ratio = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.75 * len(classes) + 2.6, 0.65 * len(classes) + 1.8))
    ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(classes)):
        for c in range(len(classes)):
            ax.text(c, r, int(cm[r, c]), ha="center", va="center", fontsize=9,
                    color="white" if ratio[r, c] > 0.6 else "#2C2C2A")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    _finish(fig, title)
