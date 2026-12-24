"""Step ⑥ · Balancing: NO undersampling, every file left after step ② is kept. Families with fewer than `threshold` files get their train
images augmented in the same step, families with `threshold` files or more do not. Reducing every family to the smallest one is still available
in undersample_balance (Config.undersample = True, off by default)."""
import numpy as np


def undersample_balance(table, seed=42):
    """Every class keeps exactly n_min samples (n_min = size of the SMALLEST class), chosen at random inside the class (seeded).
    Returns (balanced table, n_min)."""
    rng = np.random.default_rng(seed)
    n_min = int(table.label.value_counts().min())
    chosen = [i for _, group in table.groupby("label") for i in rng.choice(group.index.to_numpy(), n_min, replace=False)]
    return table.loc[sorted(chosen)].copy(), n_min


def families_to_augment(table, threshold=1000):
    """The families (sorted by name) with FEWER than `threshold` files in table: their train images are augmented in the same step.
    threshold = None: every family."""
    counts = table.label.value_counts()
    return sorted(counts.index if threshold is None else counts[counts < threshold].index)
