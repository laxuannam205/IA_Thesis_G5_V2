"""Step ⑤ · 60 / 20 / 20 split inside each class.
Temporal (Config.split_method = "temporal", the default): oldest 60% -> train, next 20% -> val (⑧, epoch selection), newest 20% -> test (⑨, held out);
a class without timestamps is shuffled with the seed and cut the same way.
Random (Config.split_method = "random", first built as the random8 build of 2026-11-24): EVERY class is shuffled with the seed and cut the same way; the first-seen
timestamps are ignored at this step only (① still sorts by them, ② still keeps the earliest file of a duplicate group)."""
import numpy as np
import pandas as pd

SPLIT_ORDER = ["train", "val", "test"]    # from oldest to newest (temporal split)
METHODS = ("temporal", "random")


def split_dataset(table, ratio=(0.6, 0.2, 0.2), seed=42, method="temporal"):
    """Adds the columns 'split' and 'split_method', splitting inside each class. ratio = (train, val, test).
    method = "temporal": a class whose files all have timestamps is sorted old -> new, the oldest part -> train, the next -> val, the newest -> test;
    a class missing timestamps (e.g. benign) is shuffled inside the class (seeded) and cut the same way.
    method = "random": every class is shuffled inside the class and cut the same way (one seeded generator, the classes in alphabetical order), timestamps ignored."""
    if abs(sum(ratio) - 1) > 1e-9:
        raise ValueError(f"The split ratios must sum to 1 (currently {sum(ratio):g})")
    if method not in METHODS:
        raise ValueError(f"split_method must be one of {METHODS} (currently {method!r})")
    rng = np.random.default_rng(seed)
    table = table.assign(split="", split_method="")
    for label, group in table.groupby("label"):
        n = len(group)
        n_val, n_test = round(n * ratio[1]), round(n * ratio[2])
        n_train = n - n_val - n_test
        has_time = bool(group.timestamp.notna().all())
        if method == "temporal" and has_time:
            idx, how = group.sort_values("timestamp", kind="stable").index.to_numpy(), "temporal"
        else:
            idx, how = rng.permutation(group.index.to_numpy()), ("random (timestamps ignored)" if has_time else "random (no timestamps)")
        table.loc[idx[:n_train], "split"] = "train"
        table.loc[idx[n_train:n_train + n_val], "split"] = "val"
        table.loc[idx[n_train + n_val:], "split"] = "test"
        table.loc[idx, "split_method"] = how
    return table


def _timed(table):
    """The rows of the classes whose files ALL have a timestamp (whatever the split method)."""
    return table[table.groupby("label").timestamp.transform(lambda s: s.notna().all())]


def check_split_order(table):
    """Temporally split classes: True if no train image is newer than a val image and no val image is newer than a test image."""
    result = {}
    for label, group in table[table.split_method == "temporal"].groupby("label"):
        t = {split: group.timestamp[group.split == split] for split in SPLIT_ORDER}
        result[label] = bool(t["train"].max() <= t["val"].min() and t["val"].max() <= t["test"].min())
    return result


def check_split_overlap(table):
    """Every class whose files all have timestamps: True if the first-seen ranges of train, val and test overlap (what a random split gives),
    False if train is older than val and val older than test (a temporal split)."""
    result = {}
    for label, group in _timed(table).groupby("label"):
        t = {split: group.timestamp[group.split == split] for split in SPLIT_ORDER}
        result[label] = not bool(t["train"].max() <= t["val"].min() and t["val"].max() <= t["test"].min())
    return result


def time_ranges(table):
    """Each class whose files all have timestamps: the time range (earliest → latest, UTC) of every split (a temporal split gives disjoint ranges, a random split overlapping ones)."""
    ranges = {label: {split: f"{g.min():%Y-%m-%d} → {g.max():%Y-%m-%d}" if len(g) else "—"
                      for split in SPLIT_ORDER for g in [group.timestamp[group.split == split]]}
              for label, group in _timed(table).groupby("label")}
    return pd.DataFrame(ranges).T


def image_counts(table):
    """Number of images of each class in every split (rows = classes, columns = train / val / test)."""
    return pd.crosstab(table.label, table.split).reindex(columns=SPLIT_ORDER, fill_value=0)
