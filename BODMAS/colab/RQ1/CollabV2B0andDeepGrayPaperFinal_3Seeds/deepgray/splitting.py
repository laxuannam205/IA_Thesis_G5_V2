# -*- coding: utf-8 -*-
"""Steps 5-7: class selection, augmentation and train/val/test split.

The paper brings the number of images per class to a target by augmentation and then splits 60/20/20 (11,501 / 3,835 / 3,836):
AUGMENT FIRST, SPLIT AFTERWARDS. Doing it in exactly that order has a weakness: augmented copies of the same original file can fall into both
train and test, making the evaluation results HIGHER THAN REALITY (leakage). `SPLIT_BEFORE_AUGMENT` chooses the order; the roles of Step 6 and
Step 7 change with the mode:

  Mode    Configuration                                    Step 6                  Step 7                          Leakage
  A       SPLIT_BEFORE_AUGMENT=True,  AUGMENT_VAL_TEST=False   split originals   augment the training set ONLY      0
  B       SPLIT_BEFORE_AUGMENT=True,  AUGMENT_VAL_TEST=True    split originals   augment within each subset         0
  C       SPLIT_BEFORE_AUGMENT=False (default, paper)          augment           split (stratified by class)        PRESENT
  C + GROUP_SPLIT_PAPER_ORDER=True: split by source_id group, so no leakage, but the subset sizes deviate from the paper.

Split (exactly 11,501 / 3,835 / 3,836): stratified per CLASS, test 20 % first and then val = 25 % of the remainder, random_state = SEED.
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .augmentation import augment_params, generate_augmented_images
from .config import (PAPER_SPLIT_TOTALS, PAPER_TARGET_COUNTS, PAPER_TOTAL, SPLIT_NAMES, per_class_split_sizes,
                     required_min_samples, val_fraction_of_rest)
from .images import stage1_params
from .sources import apply_caps, build_plan, normalize_label, select_class
from .utils import DGError, fingerprint, make_item_id, make_rng

REASON_TEXT = {
    "no_label": "No label", "excluded_category": "One of the 7 BODMAS categories excluded by the paper",
    "class_not_selected": "A class of the paper that was not selected", "unknown_label": "Label does not belong to any known class",
    "unreadable_file": "File could not be read", "too_large": "File too large", "invalid_image": "Invalid image",
    "over_cap": "Over the cap of the class plan (not drawn)", "error": "Processing error", "out_of_memory": "Out of memory",
}
CANON = ["source_id", "label", "label_source", "source_name"]   # canonical order: decides the split and sampling results
META_COLS = ["label_source", "match_method", "source_name", "size_bytes", "width", "height", "padding_bytes",
             "pca_k", "pca_var_ratio", "pca_skipped", "constant"]
MODE_TEXT = {"A": "A - split the original samples first, augment the training set only (validation/test = original images, no leakage)",
             "B": "B - split the original samples first, then augment within each subset (no leakage; validation/test contain synthetic images)",
             "C": "C - Data Augmentation first, then split (paper order; leakage PRESENT)"}
ROLES = {"A": ("SPLIT the original samples", "AUGMENT the training set only"),
         "B": ("SPLIT the original samples", "AUGMENT within each subset"),
         "C": ("AUGMENT the whole class", "SPLIT")}


def split_mode(cfg):
    if not cfg["SPLIT_BEFORE_AUGMENT"]:
        return "C"
    return "B" if cfg["AUGMENT_VAL_TEST"] else "A"


# ═══ Step 5 – Select classes ═══
def select_classes(ctx, images_df):
    """Keep the samples of the selected classes; every rejected sample carries ONE reason. Returns (selected_df, rejected_df, plan_df, warnings).

    Identical content (same SHA-256) is NOT rejected: the 2nd and later duplicates get source_id = SHA-256('<sha>#<rank>') so that ids, file
    names and augmentation seeds do not overwrite each other; the first copy and every non-duplicate keep their source_id UNCHANGED."""
    work = images_df.sort_values(["source_id", "label", "label_source", "source_name"], kind="stable").reset_index(drop=True)
    norm, reason = [], []
    for status, label in zip(work["status"], work["label"]):
        if status != "ok":
            norm.append(None if pd.isna(label) else normalize_label(label))
            reason.append(status)
        else:
            n, r = select_class(label, ctx.classes)
            norm.append(n)
            reason.append(r)
    work["label_norm"], work["reason"] = norm, reason
    keep = work[work["reason"].isna()]
    for sha, grp in keep[keep["source_id"].duplicated(keep=False)].groupby("source_id", sort=False):
        for rank, idx in enumerate(grp.index[1:], start=1):
            work.loc[idx, "source_id"] = hashlib.sha256(f"{sha}#{rank}".encode()).hexdigest()
    kept = work[work["reason"].isna()]
    if kept.empty:
        raise DGError("DG-PL-006", "No sample is left after the class-selection step.",
                      "See the table of rejection reasons: " + str(work["reason"].value_counts().to_dict()))
    plan, problems, warns = build_plan(ctx.cfg, kept["label_norm"].value_counts().to_dict())
    if problems:
        raise DGError("DG-PL-007", "Invalid class plan:\n   - " + "\n   - ".join(problems),
                      "The dataset needs at least 2 classes, each with enough original samples to split into train/val/test.")
    chosen, over = apply_caps(kept, plan, ctx.seed, label_col="label_norm")
    work.loc[over.index, "reason"] = "over_cap"
    selected = chosen.assign(label=chosen["label_norm"]).drop(columns=["label_norm", "reason"]).reset_index(drop=True)
    rejected = work[work["reason"].notna()].copy()
    rejected["reason_text"] = rejected["reason"].map(REASON_TEXT)
    return selected, rejected, plan, warns


# ═══ Split ═══
def split_step(labels, ratios, random_state):
    """-> (indices of train, val, test) in `labels`. Stratified per CLASS: take the test set first, then val from the remainder."""
    _tr, va, te = ratios
    need = required_min_samples(ratios)
    by_class = {}
    for i, lab in enumerate(labels):
        by_class.setdefault(lab, []).append(i)
    short = {lab: len(v) for lab, v in by_class.items() if len(v) < need}
    if short:
        raise DGError("DG-PL-003", f"The following classes have too few samples for a stratified split (at least {need} per class are needed): {short}",
                      "Add samples for these classes or remove the classes from CLASSES.")
    train, val, test = [], [], []
    for lab in sorted(by_class):
        ci = by_class[lab]
        c_rest, c_test = train_test_split(ci, test_size=te, random_state=random_state, shuffle=True) if te > 0 else (ci, [])
        c_train, c_val = (train_test_split(c_rest, test_size=val_fraction_of_rest(ratios), random_state=random_state, shuffle=True)
                          if va > 0 else (c_rest, []))
        train.extend(c_train)
        val.extend(c_val)
        test.extend(c_test)
    return sorted(train), sorted(val), sorted(test)


def plan_split_counts(originals, targets, ratios):
    """Final number of images (train, val, test) of a class in mode B: every subset is topped up from ITS OWN original samples to its target; a subset
    that already has enough keeps all its original samples. The excess caused by rounding is subtracted from the augmented count of the most
    over-filled subset; no original sample is dropped."""
    finals = [max(o, t) for o, t in zip(originals, targets)]
    goal = max(sum(originals), sum(targets))
    ideal = [r * goal for r in ratios]
    excess = sum(finals) - goal
    while excess > 0:
        reducible = [i for i in range(3) if finals[i] > originals[i]]
        i = max(reducible, key=lambda j: (finals[j] - ideal[j], -j))
        finals[i] -= 1
        excess -= 1
    return tuple(finals)


def plan_anti_leakage(labels, target_counts, ratios, random_state):
    """The 'split' half of mode A/B: which original sample goes into which subset (indices in `labels`) + the per-class count plan."""
    train, val, test = split_step(labels, ratios, random_state)
    members = {"train": train, "val": val, "test": test}
    plan, adjusted = {}, []
    for label in sorted(target_counts):
        originals = tuple(sum(1 for i in members[n] if labels[i] == label) for n in SPLIT_NAMES)
        targets = per_class_split_sizes(int(target_counts[label]), ratios)
        finals = plan_split_counts(originals, targets, ratios)
        if sum(finals) > sum(originals) and finals != tuple(max(o, t) for o, t in zip(originals, targets)):
            adjusted.append(label)
        plan[label] = {"originals": dict(zip(SPLIT_NAMES, originals)), "targets": dict(zip(SPLIT_NAMES, targets)),
                       "final": dict(zip(SPLIT_NAMES, finals))}
    return members, plan, adjusted


def group_split(pool, ratios, seed):
    """Split by source_id GROUP (every copy of an original file goes into the same subset), stratified per class [New]. For each class: the groups
    are shuffled with the seed and then assigned in turn to the subset that is furthest below its ratio, so the counts are only approximate."""
    out = pd.Series(index=pool.index, dtype=object)
    for label, g in pool.groupby("label", sort=False):
        groups = list(g.groupby("source_id", sort=False).groups.values())
        order = make_rng(seed, label, "group_split").permutation(len(groups))
        want = {n: r * len(g) for n, r in zip(SPLIT_NAMES, ratios)}
        have = dict.fromkeys(SPLIT_NAMES, 0)
        for gi in order:
            name = max((n for n in SPLIT_NAMES if want[n] > 0), key=lambda n: want[n] - have[n])
            out.loc[groups[gi]] = name
            have[name] += len(groups[gi])
    return out.tolist()


def leakage_stats(df):
    """Leakage index: number of val/test images whose `source_id` is also in train (L), L/(val+test), number of original files in more than one subset."""
    train_src = set(df.loc[df["split"] == "train", "source_id"])
    ev = df[df["split"].isin(["val", "test"])]
    leaked = int(ev["source_id"].isin(train_src).sum())
    n_sets = df.groupby("source_id")["split"].nunique()
    return {"leaked_images": leaked, "eval_images": int(len(ev)), "index": leaked / len(ev) if len(ev) else 0.0,
            "sources_in_multiple_splits": int((n_sets > 1).sum())}


def paper_match_report(df):
    """Compare image counts with the paper: per class (after balancing), per subset and in total -> list of differences (empty = exact match)."""
    issues = []
    per_class = df.groupby("label").size()
    for lab, want in PAPER_TARGET_COUNTS.items():
        got = int(per_class.get(lab, 0))
        if got != want:
            issues.append(f"{lab}: {got:,} ≠ {want:,}")
    per_split = df["split"].value_counts()
    for name, want in PAPER_SPLIT_TOTALS.items():
        got = int(per_split.get(name, 0))
        if got != want:
            issues.append(f"{name}: {got:,} ≠ {want:,}")
    if len(df) != PAPER_TOTAL:
        issues.append(f"total: {len(df):,} ≠ {PAPER_TOTAL:,}")
    return issues


# ═══ Steps 6 and 7 ═══
def aug_fp(ctx):
    """Fingerprint of the augmented-image cache. An image (source_id, k) depends only on the seed, source_id, k, the original image and the
    transformation parameters (not on the target), so the same fingerprint means it can be reused."""
    profile, params = augment_params(ctx.cfg)
    return fingerprint(ctx.seed, profile, params, ctx.cfg["AUGMENT_SOURCE"], fingerprint(stage1_params(ctx.cfg)),
                       ctx.cfg["TARGET_SIZE"])


def make_entries(ctx, label, originals, target, purpose, aug_dir, tasks):
    """Keep EVERY original sample of a class (or of a subset), generate max(0, target - n) additional augmented copies (the generation is collected in
    `tasks` to run in parallel). originals: [(source_id, png_path)] -> [dict(source_id, aug_index, png_path)]."""
    entries = [{"source_id": sid, "aug_index": 0, "png_path": p} for sid, p in originals]
    n = len(originals)
    needed = max(0, int(target) - n)
    if needed == 0 or n == 0:
        return entries
    sel = make_rng(ctx.seed, label, purpose)
    if ctx.cfg["AUGMENT_SOURCE"] == "balanced":   # every original sample receives floor/ceil(needed / n) copies
        full, rem = divmod(needed, n)
        order = np.concatenate([np.tile(np.arange(n), full), sel.permutation(n)[:rem]]).astype(int)
    else:   # as in 'app': random draw WITH replacement
        order = sel.integers(0, n, size=needed)
    counters = {}
    for idx in order:
        sid, src = originals[int(idx)]
        counters[sid] = counters.get(sid, 0) + 1
        k = counters[sid]
        out = aug_dir / f"{make_item_id(sid, k)}.png"
        tasks.append((str(ctx.abs_path(src)), str(out), sid, k))
        entries.append({"source_id": sid, "aug_index": k, "png_path": ctx.rel_to_work(out)})
    return entries


def step6(ctx, selected_df, plan_df):
    """Step 6 (the role changes with the mode): A/B = split the original samples; C = augment the whole class. Returns the state for step7."""
    mode = split_mode(ctx.cfg)
    kept = selected_df.sort_values(CANON, kind="stable").reset_index(drop=True)
    targets = {r.label: int(r.target) for r in plan_df.itertuples() if r.used > 0}
    counts = kept["label"].value_counts().to_dict()
    need_n = required_min_samples(ctx.ratios)
    basis = counts if mode in ("A", "B") else {lab: max(c, targets.get(lab, c)) for lab, c in counts.items()}
    short = {lab: c for lab, c in basis.items() if c < need_n}
    if short:   # report the error BEFORE doing heavy work
        raise DGError("DG-PL-003", f"Classes with too few samples to split into train/val/test (at least {need_n} are needed): {short}")
    state = {"mode": mode, "targets": targets, "warnings": []}
    if mode in ("A", "B"):
        members, split_plan, adjusted = plan_anti_leakage(kept["label"].tolist(), targets, ctx.ratios, ctx.seed)
        split_of = {i: name for name in SPLIT_NAMES for i in members[name]}
        kept["split"] = [split_of[i] for i in range(len(kept))]
        if mode == "A":   # only train is topped up; val/test keep exactly the original samples
            for pl in split_plan.values():
                o, t = pl["originals"], pl["targets"]
                pl["final"] = {"train": max(o["train"], t["train"]), "val": o["val"], "test": o["test"]}
        elif adjusted:
            state["warnings"].append(f"In class(es) {', '.join(adjusted)} one subset received more original samples than its target (rounding): "
                                     "the number of augmented images in the other subsets is reduced accordingly; no original sample is dropped.")
        state.update(items=kept, split_plan=split_plan)
    else:
        aug_dir = ctx.work / "images_aug" / aug_fp(ctx)
        aug_dir.mkdir(parents=True, exist_ok=True)
        rows, tasks = [], []
        for label in kept["label"].drop_duplicates():   # classes in order of appearance; original samples first, then the augmented copies
            grp = kept[kept["label"] == label]
            for e in make_entries(ctx, label, list(zip(grp["source_id"], grp["png_path"])), targets.get(label, len(grp)),
                                  "augment_class_balance", aug_dir, tasks):
                rows.append({"label": label, **e})
        state["new_images_generated"] = generate_augmented_images(ctx, tasks)
        state["items"] = pd.DataFrame(rows)
        state["warnings"].append("Paper order (Data Augmentation first, split afterwards): augmented copies of the same source file may fall "
                                 "into both the training set and the validation/test sets.")
    return state


def step7(ctx, state, selected_df):
    """Step 7: A/B = augment within each subset; C = split. Returns split_df (one row per image)."""
    mode, items = state["mode"], state["items"]
    if mode in ("A", "B"):
        aug_dir = ctx.work / "images_aug" / aug_fp(ctx)
        aug_dir.mkdir(parents=True, exist_ok=True)
        rows, tasks = [], []
        for name in SPLIT_NAMES:
            part = items[items["split"] == name]
            for label in part["label"].drop_duplicates():
                grp = part[part["label"] == label]
                originals = list(zip(grp["source_id"], grp["png_path"]))
                tgt = state["split_plan"][label]["final"][name]
                for e in make_entries(ctx, label, originals, tgt, f"augment_class_balance:{name}", aug_dir, tasks):
                    rows.append({"label": label, "split": name, **e})
        state["new_images_generated"] = generate_augmented_images(ctx, tasks)
        final = pd.DataFrame(rows)
    else:   # mode C: split after augmentation
        final = items.reset_index(drop=True).copy()
        if ctx.cfg["GROUP_SPLIT_PAPER_ORDER"]:
            final["split"] = group_split(final, ctx.ratios, ctx.seed)
        else:
            split_list = [None] * len(final)
            for name, ids in zip(SPLIT_NAMES, split_step(final["label"].tolist(), ctx.ratios, ctx.seed)):
                for i in ids:
                    split_list[i] = name
            final["split"] = split_list
    final["id"] = [make_item_id(s, k) for s, k in zip(final["source_id"], final["aug_index"])]
    final["is_augmented"] = final["aug_index"] > 0
    ref = selected_df.drop_duplicates("source_id").set_index("source_id")[META_COLS]
    final = final.join(ref, on="source_id")
    final = final[["id", "source_id", "label", "split", "is_augmented", "aug_index", "png_path"] + META_COLS].reset_index(drop=True)
    if final["id"].duplicated().any():
        raise DGError("DG-PL-009", f"{int(final['id'].duplicated().sum())} image ids are duplicated.")
    if mode in ("A", "B") or ctx.cfg["GROUP_SPLIT_PAPER_ORDER"]:
        assert leakage_stats(final)["sources_in_multiple_splits"] == 0, "The mode is leak-free but a source_id is still in more than one subset!"
    return final
