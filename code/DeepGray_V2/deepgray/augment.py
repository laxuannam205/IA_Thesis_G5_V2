"""Step ⑥ · Image augmentation, train split ONLY: the rotation–flip symmetries of the square, written as in the report (Chapter 3, Step 6, Eq. 5lop-d4):
the p4m group of Cohen & Welling (ICML 2016, Group Equivariant Convolutional Networks, section 4.3, Eq. 4) restricted to zero translation (u, v) = (0, 0).

    g(m, r, u, v) = [ (-1)^m cos(rπ/2)   -(-1)^m sin(rπ/2)   u ]
                    [        sin(rπ/2)           cos(rπ/2)   v ]        m ∈ {0, 1} mirror, 0 ≤ r < 4 quarter turns, (u, v) translation
                    [               0                   0    1 ]
    [L_g f](x) = f(g⁻¹ x)        the pixel landing at x is the one that came from g⁻¹ x (x = [x y 1]ᵀ, a column vector)

Pixel coordinates (coordinate_matrix): x = column − (W − 1)/2, y = row − (H − 1)/2, origin at the image centre, y pointing DOWN (rows grow downwards, the
image convention). With y down, r = 1 shows on screen as a quarter turn clockwise, and (m, r) = (1, 1) is the transpose (swap of x and y).

Every original train image of the families flagged by the balancing rule of ⑥ yields ALL the cases of the `augmentation` config (Config.augmentation), by
default DEFAULT = the 7 non-identity elements with (u, v) = (0, 0):
    m = 0, r = 1, 2, 3       three quarter-turn rotations              (names "p4m rotation")
    m = 1, r = 0, 1, 2, 3    mirror left ↔ right, transpose, mirror top ↔ bottom, anti-transpose   (names "p4m reflection")
→ every original yields 8 versions (original + 7), all PERMUTATIONS of the pixels of a square image: no pixel lost, none added, no interpolation, no padding.
Limit (Config.augment_cap = "largest", 2026-12-05): after augmentation an augmented family may not have more train images than the largest family has
train images; a family that would exceed it gets fewer cases per original (see augment_train).

Relation to Nisa et al., Applied Sciences 2020, 10, 4966, section 3.3 (Table 2, Algorithm 1), the formulas this module used before 2026-12-05: the same 8 images
are T1 (horizontal flip), T2 (rotation β = 90°, 180°, 270°) and T1 then T2. Element by element (y down): T1 = g(1, 0); T2 β = g(0, (4 − β/90) mod 4);
T1 then T2 β = g(1, β/90). nisa_equivalent() gives this table and the notebook (cell 6b) checks it pixel for pixel. The Nisa transforms are kept below
(T1, T2, T1T2, T3, vertical flip) so that other configurations can use them; T3 (flip then shift) and oblique angles are not used: they push part of the
image out of the frame and fill the gap with 0, a fake band of 0x00 bytes (measured on 515 T3 images of an earlier run: 9.80 % of the image lost on
average, 0.59 – 18.93 %).
"""
import hashlib

import numpy as np
import pandas as pd

ROTATION_RANGE = (0, 180)   # Nisa section 3.3: rotation by a random angle from 0° to 180° (when T2 is a number of random cases)
SHIFT_RATIO = 0.10          # T3: Tx, Ty random within ±10% of the image side (the paper gives no range)
TRANSFORMS = ("p4m rotation", "p4m reflection", "T1 horizontal flip", "T1 vertical flip", "T2 rotation", "T1+T2 rotation", "T3")
P4M = ("p4m rotation", "p4m reflection")
P4M_DEFAULT = [[0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]]       # (m, r) of the 7 non-identity rotation–flip symmetries, (u, v) = (0, 0)
DEFAULT = {"p4m": P4M_DEFAULT}                                               # 7 images per original
P4M_NAMES = {(0, 0): "identity", (0, 1): "rotation r = 1", (0, 2): "rotation r = 2", (0, 3): "rotation r = 3", (1, 0): "mirror left ↔ right",
             (1, 1): "transpose", (1, 2): "mirror top ↔ bottom", (1, 3): "anti-transpose"}   # what each g(m, r) does to the image (y down)
_COS, _SIN = (1, 0, -1, 0), (0, 1, 0, -1)                                    # cos(rπ/2), sin(rπ/2) for r = 0..3, exact


# ---- the report's formula: p4m of Cohen & Welling, Eq. 4 ----
def g_p4m(m, r, u=0, v=0):
    """g(m, r, u, v) of Eq. (5lop-d4), a 3 × 3 integer matrix acting on column vectors [x y 1]ᵀ."""
    if m not in (0, 1) or not 0 <= r < 4:
        raise ValueError(f"p4m needs m ∈ {{0, 1}} and 0 ≤ r < 4, got m = {m}, r = {r}")
    s = (-1) ** m
    return np.array([[s * _COS[r], -s * _SIN[r], u], [_SIN[r], _COS[r], v], [0, 0, 1]], dtype=int)


def p4m_operator(image, g):
    """[L_g f](x) = f(g⁻¹ x): every pixel x of the new image takes the value of the source pixel g⁻¹ x (column vectors, origin at the centre).
    A source point outside the image (only possible with a translation u, v ≠ 0) gives 0. With (u, v) = (0, 0) on a square image this is a permutation of the pixels."""
    H, W = image.shape
    X = coordinate_matrix(H, W).T                       # 3 × n, columns [x y 1]ᵀ
    src = np.linalg.inv(g) @ X                          # g⁻¹ x
    cols, rows = np.rint(src[0] + (W - 1) / 2).astype(int), np.rint(src[1] + (H - 1) / 2).astype(int)
    inside = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
    new = np.zeros(H * W, image.dtype)
    new[inside] = image[rows[inside], cols[inside]]
    return new.reshape(H, W)


def nisa_equivalent(m, r):
    """The Nisa et al. transform that gives the same image as g(m, r) with (u, v) = (0, 0) (y down): (name, angle β or None)."""
    if m == 0:
        return ("identity", None) if r == 0 else ("T2 rotation", float((4 - r) % 4 * 90))
    return ("T1 horizontal flip", None) if r == 0 else ("T1+T2 rotation", float(r * 90))


# ---- Nisa et al. Table 2: affine matrices p (row-vector form: [x' y' 1] = [x y 1] · p), kept for other configurations and for the cross-check ----
def p_flip():                 # T1 Flipping
    return np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)


def p_rotate(beta_deg):       # T2 Rotation, β = rotation angle (degrees)
    b = np.deg2rad(beta_deg)
    return np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])


def p_t3(Tx, Ty):             # T3 (called "Scaling" in Table 2): the last row holds Tx, Ty
    return np.array([[-1, 0, 0], [0, 1, 0], [Tx, Ty, 1]], dtype=float)


def p_flip_v():               # vertical flip: Algorithm 1 ("image flipping (Vertical and Horizontal)")
    return np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=float)


def p_flip_rotate(beta_deg):  # T1+T2: horizontal flip THEN rotation β. Row-vector form, so [x y 1] · p_flip · p_rotate = product of the two Table 2 matrices
    return p_flip() @ p_rotate(beta_deg)    # (entry [2, 2] = 0 like the paper's p_flip; affine_transform only uses the 2×2 block and the shift row)


def coordinate_matrix(H, W):
    """Each row [x y 1] is the coordinate of one pixel (origin at the image centre, y down) — Eq. (2) of Nisa et al. (A_k)."""
    rows, cols = np.mgrid[0:H, 0:W]
    x, y = cols.ravel() - (W - 1) / 2, rows.ravel() - (H - 1) / 2
    return np.column_stack([x, y, np.ones_like(x)])


def forward_transform(image, p):
    """Literal Eq. (3) of Nisa et al.: M_t = A_k · p, then every pixel is placed at its new coordinate (rotations leave holes: for comparison only)."""
    H, W = image.shape
    Mt = coordinate_matrix(H, W) @ p
    cols, rows = np.rint(Mt[:, 0] + (W - 1) / 2).astype(int), np.rint(Mt[:, 1] + (H - 1) / 2).astype(int)
    inside = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
    new = np.zeros(H * W, image.dtype)
    new[rows[inside] * W + cols[inside]] = image.ravel()[inside]
    return new.reshape(H, W)


def affine_transform(image, p):
    """Nisa et al. Eq. (3) applied BACKWARDS so the new image has no holes: every point (x', y') of the new image takes the value
    of the source point (x, y) = ((x', y') − t) · L⁻¹ (L = top-left 2×2 block of p, t = [Tx Ty]); outside the source image = 0 (black).
    Nearest point, no interpolation, so no new byte values are created."""
    H, W = image.shape
    A = coordinate_matrix(H, W)
    L, t = p[:2, :2], p[2, :2]
    src = (A[:, :2] - t) @ np.linalg.inv(L)
    cols, rows = np.rint(src[:, 0] + (W - 1) / 2).astype(int), np.rint(src[:, 1] + (H - 1) / 2).astype(int)
    inside = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
    new = np.zeros(H * W, image.dtype)
    new[inside] = image[rows[inside], cols[inside]]
    return new.reshape(H, W)


def transform_image(name, image, matrix):
    """Applies the matrix of make_transform(name, …): p4m cases by [L_g f](x) = f(g⁻¹ x), Nisa cases by affine_transform."""
    return p4m_operator(image, matrix) if name in P4M else affine_transform(image, matrix)


def make_transform(name, rng, H, W, param=None):
    """(matrix, parameter description) for one transform. p4m: param = (m, r) → g(m, r, 0, 0) (column-vector form). Nisa: param = fixed parameter
    (angle β of T2; (Tx, Ty) of T3), None = random from rng (seeded); matrix p in row-vector form."""
    if name in P4M:
        m, r = (int(v) for v in param)
        return g_p4m(m, r), f"m = {m}, r = {r}"
    if name in ("T1 horizontal flip", "T1"):
        return p_flip(), ""
    if name in ("T1 vertical flip", "vertical flip"):
        return p_flip_v(), ""
    if name == "T2 rotation":
        if param is not None:
            beta = float(param)
            return p_rotate(beta), f"β = {beta:g}°"
        beta = rng.uniform(*ROTATION_RANGE)
        return p_rotate(beta), f"β = {beta:.0f}°"
    if name == "T1+T2 rotation":
        if param is not None:
            beta = float(param)
            return p_flip_rotate(beta), f"β = {beta:g}°"
        beta = rng.uniform(*ROTATION_RANGE)
        return p_flip_rotate(beta), f"β = {beta:.0f}°"
    if name == "T3":
        if param is not None:
            Tx, Ty = int(param[0]), int(param[1])
        else:
            dx, dy = round(SHIFT_RATIO * W), round(SHIFT_RATIO * H)
            Tx, Ty = int(rng.integers(-dx, dx + 1)), int(rng.integers(-dy, dy + 1))
        return p_t3(Tx, Ty), f"Tx = {Tx}, Ty = {Ty}"
    raise ValueError(f"No transform {name!r}; the transforms are: {TRANSFORMS}")


def cases(config=None):
    """Expands the augmentation config into a list [(transform name, fixed parameter or None = random), ...].
    config = {"p4m": [[m, r], ...] (elements g(m, r) of p4m with (u, v) = (0, 0); the identity [0, 0] is not allowed),
              Nisa et al. (optional): "T1": ["horizontal", "vertical"] (flip kinds),
              "T2": [45, 90, ...] (fixed angles) or k (k random angles in ROTATION_RANGE),
              "T1T2": [90, 180, 270] (horizontal flip then rotation by fixed angles) or k (k random angles),
              "T3": [[Tx, Ty], ...] (fixed shifts) or k (k random shifts)}; None = DEFAULT."""
    cfg = DEFAULT if config is None else config
    lst = []
    for mr in cfg.get("p4m", []):
        m, r = (int(v) for v in mr)
        g_p4m(m, r)                                               # validates m and r
        if (m, r) == (0, 0):
            raise ValueError("p4m [0, 0] is the identity: it would only repeat the original image")
        lst.append(("p4m rotation" if m == 0 else "p4m reflection", (m, r)))
    for kind in cfg.get("T1", []):
        if kind not in ("horizontal", "vertical"):
            raise ValueError(f"T1 only accepts 'horizontal' or 'vertical', got {kind!r}")
        lst.append(("T1 horizontal flip" if kind == "horizontal" else "T1 vertical flip", None))
    t2 = cfg.get("T2", 0)
    lst += [("T2 rotation", None)] * int(t2) if isinstance(t2, int) else [("T2 rotation", float(b)) for b in t2]
    t12 = cfg.get("T1T2", 0)
    lst += [("T1+T2 rotation", None)] * int(t12) if isinstance(t12, int) else [("T1+T2 rotation", float(b)) for b in t12]
    t3 = cfg.get("T3", 0)
    lst += [("T3", None)] * int(t3) if isinstance(t3, int) else [("T3", (int(v[0]), int(v[1]))) for v in t3]
    fixed = [(t, pr) for t, pr in lst if pr is not None or t in ("T1 horizontal flip", "T1 vertical flip")]
    if len(set(fixed)) != len(fixed):
        raise ValueError("The augmentation config repeats a fixed case")
    return lst


def describe_case(name, param):
    if name in P4M:
        return f"g(m = {param[0]}, r = {param[1]}) {P4M_NAMES[tuple(param)]}"
    if param is None:
        return name if name in ("T1 horizontal flip", "T1 vertical flip") else f"{name} (random)"
    return f"{name} {param:g}°" if name in ("T2 rotation", "T1+T2 rotation") else f"{name} ({param[0]}, {param[1]})"


def image_hash(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def cap_limit(table, cap):
    """The largest number of TRAIN images a family may have after augmentation. cap = "largest": the train image count of the largest family before
    augmentation (originals); an int: that number; None: no limit (returns None)."""
    if cap is None:
        return None
    if cap == "largest":
        return int(table[table.split == "train"].label.value_counts().max())
    return int(cap)


def augment_train(table, images, seed=42, config=None, classes=None, cap=None):
    """Augmentation of the TRAIN SPLIT: every original image a_k yields all the cases of cases(config) (in that order),
    appended as rows to the table (indices from 1,000,000, columns augmentation / aug_params / source_image). New images go into `images`: if `images`
    is a pca.ImageStore (has rebuild) only (source image, matrix) is recorded and the image is rebuilt when needed (saves RAM); a plain dict keeps the image.
    A generated image identical (SHA-256) to an existing one: a random case draws other parameters (at most 20 tries), a fixed case
    (p4m element, flip, fixed angle) is dropped and recorded in table.attrs["augmentation"]["skipped"].
    classes: augment only the train images of these families (flagged by the balancing rule of ⑥); None = every family.
    cap (Config.augment_cap, 2026-12-05): after augmentation no family may have more train images than cap_limit(table, cap) ("largest" = the largest
    family's train images). A family that would exceed it gets limit − n new images instead of n × len(cases): every original gets the same number of
    cases (± 1; which originals get one more is drawn with the seed), each original's cases are taken in a seeded random order (a case that only repeats an
    existing image is skipped and the next one taken). A family that stays under the limit is augmented exactly as without a cap (same cases, same order)."""
    rng = np.random.default_rng(seed)
    case_list = cases(config)
    table = table.assign(augmentation="", aug_params="", source_image=table.index)
    train = table[table.split == "train"]
    if classes is not None:
        train = train[train.label.isin(classes)]
    limit = cap_limit(table, cap)
    sel_rng = np.random.default_rng([seed, 6])          # own stream, drawn only for a family that the limit cuts: the other families are unchanged
    plan, per_class = {}, {}                            # plan: original → (number of new images, order of the case indices)
    for label, group in train.groupby("label"):
        idx, n_cases = group.index.to_numpy(), len(case_list)
        full = len(idx) * n_cases
        allowed = full if limit is None else max(0, min(full, limit - len(idx)))
        per_class[label] = {"originals": len(idx), "new_without_cap": full, "new_allowed": allowed, "cut": allowed < full}
        if allowed < full:
            base, extra = divmod(allowed, len(idx))
            plus = set(sel_rng.choice(idx, extra, replace=False).tolist()) if extra else set()
            for i in idx:
                plan[i] = (base + (1 if i in plus else 0), sel_rng.permutation(n_cases).tolist())
    existing = {image_hash(images[i]) for i in train.index}
    new_rows, new_id, skipped = [], 1_000_000, []
    for i in train.index:
        a_src = images[i]
        target, order = plan.get(i, (None, range(len(case_list))))
        made = 0
        for name, param in (case_list[k] for k in order):
            if target is not None and made >= target:
                break
            random = param is None and name not in ("T1 horizontal flip", "T1 vertical flip")
            for _ in range(20 if random else 1):
                p, aug_params = make_transform(name, rng, *a_src.shape, param)
                new = transform_image(name, a_src, p)
                if (h := image_hash(new)) not in existing:
                    break
            else:
                skipped.append({"source_image": i, "augmentation": name, "aug_params": aug_params})
                continue                                 # no new distinct image: drop this case
            existing.add(h)
            if hasattr(images, "rebuild"):
                images.rebuild[new_id] = (lambda src=i, name=name, p=p: transform_image(name, images[src], p))
            else:
                images[new_id] = new
            new_rows.append({**table.loc[i].to_dict(), "augmentation": name, "aug_params": aug_params, "source_image": i, "id": new_id})
            new_id += 1
            made += 1
    result = pd.concat([table, pd.DataFrame(new_rows).set_index("id").rename_axis(None)]) if new_rows else table
    made_per_class = result[(result.split == "train") & (result.augmentation != "")].label.value_counts()
    for label, d in per_class.items():
        d["new_made"] = int(made_per_class.get(label, 0))
        d["train_after"] = d["originals"] + d["new_made"]
    result.attrs["augmentation"] = {"cases": [describe_case(t, pr) for t, pr in case_list], "skipped": skipped,
                                    "classes": sorted(train.label.unique()),
                                    "cap": {"rule": cap, "limit": limit, "per_class": per_class}}
    return result
