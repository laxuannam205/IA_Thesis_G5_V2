"""⑦ V8 COMPACT (package cnn_capsule/model.py; the deepgray/cnn_capsule.py of the original v8 verbatim, TF32-fixed version, only the import line changed) · CNN + Capsule of Saxena & Das (2026) — "Model 2" of the manuscript
*Hierarchical Malware Detection, Family Identification, and Variant Attribution Using CNN-Based Hybrid Models on Grayscale Executable Images* (Zenodo DOI 10.5281/zenodo.18617994).

The architecture, the Capsule layer and the compile recipe are copied EXACTLY from the `zenodo/` package of the CNN + Capsule project (read-only copy `zenodo_goc/` inside the
original v8 project F:\DeepGray_Colab_v8_cnn_capsule, 2026-11-10; not copied into the compact build): `models.build_model(name="cnn_capsnet", mode="deepgray")`, `layers.CapsuleLayer`, `train_eval.compile_like_paper`, `config.py`.
That package imports ANOTHER `deepgray` package (ngonngu, tienich) with the same name as this one, so the two cannot be loaded together; this file contains what is needed, the layer
names are kept (conv1 … family_output) so it can be compared with the original (compared in the original v8 with test_v8_kien_truc.py: same parameter count, same shape per
layer, same weight shapes, identical output once the original weights are copied over; the compact build re-checks with test_cnn_gon.py 8).

Architecture (grayscale image S×S×1, values [0, 1]; S a multiple of 16):
    Conv2D 5×5 64 relu same → Conv2D 5×5 128 relu same stride 2 → Conv2D 3×3 128 relu same → AveragePooling2D((S/2)/8) (D4: down to 8×8×128)
    → Flatten 8,192 → Dense 1,152 relu → Reshape (24, 48) → CapsuleLayer (10 capsules × 16 dims, 3 routing rounds) → Flatten 160
    → Dense 128 relu → Dropout 0.5 → Dense softmax K classes (named `family_output`). No BatchNorm, no regularizer, trained from scratch.
    Parameters: 8 classes 1 head 9,998,472 · 5 classes 9,998,085 · table of the original package (8 classes + a 2-class benign/malware head) 9,998,730.
    The original in the PDF: 224×224×1 images and NO AveragePooling: the Dense after Flatten 1,605,632 → 1,152 = 1.85 billion parameters (about 9.66 billion at 512),
    so the original package inserts AveragePooling2D right before Flatten (deviation D4) to bring the feature map down to 8×8×128; this file keeps that exactly.
CapsuleLayer (zenodo/layers.py, the algorithm of the PDF unchanged): W [10, 24, 16, 48] glorot_uniform, no bias;
    u_hat = einsum("jidp,bip->bjid", W, u) (fix of PDF error L5: tf.matmul(W, x, transpose_b=True) raises a broadcast error);
    3 routing rounds: c = softmax(b, axis=1) (normalised over the OUTPUT capsule axis, as in the PDF), v = squash(Σ_i c·u_hat), b += u_hat·v,
    NO stop_gradient (as in the PDF). The layer always computes in float32 (even under mixed precision), the softmax output is float32 too.
Paper protocol (section 4.6; zenodo/config.py): Adam lr 1e-4, loss categorical_crossentropy, batch 32, 50 epochs, NO callback (no early stopping,
no lr reduction, no class weight), evaluated model = after the last epoch. The training loop is in cnn_capsule/train.py: train_like_paper (as in v7).
Deviation codes of the original package that apply (same names as their deviations.json): D0 fixed seed, D1 512×512×1 images, D3 a single `family` head
(the benign/malware and subfamily heads dropped; on BODMAS benign is one of the 8 family classes), D4 AveragePooling2D, D5 tf.data, D7 evaluation by
macro-F1 / confusion matrix. v8 uses ONE head for both BODMAS and RawMal-TF to be measured on the same scale as effv2b0 (v6) and CNN + BiLSTM (v7).
"""
import math

import numpy as np

try:
    from deepgray.compat import keras, L              # tf.keras (Colab: TF ≥ 2.16 → Keras 3), the same Keras as deepgray.image_loader
except ImportError:                                   # machine without TensorFlow: standalone Keras 3 — only to count parameters / inspect the structure
    import keras
    L = keras.layers
try:
    import tensorflow as tf                           # CapsuleLayer uses tf.einsum / tf.norm / tf.nn.softmax exactly like the original package
except ImportError:                                   # without TensorFlow the model cannot be built (count_params_analytic, expected_shapes still work)
    tf = None

NAME = "cnn_capsule"
ORIGINAL_NAME = "cnn_capsnet"       # name in zenodo/config.MODEL_NAMES
CAPS_CONV = ((64, (5, 5), (1, 1)), (128, (5, 5), (2, 2)), (128, (3, 3), (1, 1)))   # (filters, kernel, strides) — zenodo/config.CAPS_CONV
CAPS_DENSE = 1152                   # Dense after Flatten, then Reshape (24, 48)
CAPS_IN_NUM = 24
CAPS_IN_DIM = 48
CAPS_NUM = 10
CAPS_DIM = 16
CAPS_ROUTINGS = 3
CAPS_POOL_TARGET = 8                # D4: AveragePooling2D so that the feature map is 8×8×128 = 8,192
DROPOUT = 0.5                       # DROPOUT
DENSE_SHARED = 128                  # DENSE_SHARED
LR_PAPER = 1e-4                     # LEARNING_RATE (section 4.6 of the PDF)
EPOCHS_PAPER = 50                   # EPOCHS
BATCH_PAPER = 32                    # BATCH_SIZE
LOSS_PAPER = "categorical_crossentropy"   # LOSS
REFERENCE_PARAMS = 9_998_730        # EXPECTED_PARAMS_DEEPGRAY_512: 512×512×1, family 8 classes + malware 2 classes (table in the original notebook)
ORIGINAL_PARAMS_224 = 1_850_253_738     # EXPECTED_PARAMS_ORIGINAL: the PDF original 224×224×1, 3 heads 2 / 6 / 34, no AveragePooling (for information)


def pool_d4(image_size):
    """D4: pool_size of the AveragePooling2D before Flatten = (S / 2) / 8 (512 → 32; 224 → 14): zenodo/models.pool_d4."""
    return (int(image_size) // 2) // CAPS_POOL_TARGET


def _side_after_pool(image_size):
    """Side of the feature map after conv2 (stride 2, padding same: ⌈S/2⌉) then AveragePooling2D(pool_d4): 512 → 256 → 8."""
    return math.ceil(int(image_size) / 2) // pool_d4(image_size)


def _validate_args(n_classes, image_size, channels):
    image_size, channels, n_classes = int(image_size), int(channels), int(n_classes)
    if image_size < 16 or image_size % 16:
        raise ValueError(f"image_size must be a multiple of 16 (zenodo/models: D4 needs an exact division), got {image_size}")
    if channels not in (1, 3):
        raise ValueError(f"channels must be 1 (paper) or 3, got {channels}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be ≥ 2, got {n_classes}")
    return n_classes, image_size, channels


# ================================================== CapsuleLayer (zenodo/layers.py) ==================================================
if tf is not None:
    # tf.keras of TF 2.21 does not expose `keras.saving` through its lazy loader; standalone Keras 3 does. Both have keras.utils.register_keras_serializable
    _register = (getattr(keras, "saving", None) or keras.utils).register_keras_serializable

    @_register(package="deepgray")
    class CapsuleLayer(keras.layers.Layer):
        """Capsule layer with dynamic routing (PDF Model 2) — copied exactly from zenodo/layers.CapsuleLayer.

        Input [B, N_in, D_in] (24 × 48), output [B, num_capsules, dim_capsule] (10 × 16). Weights W [num_capsules, N_in, dim_capsule, D_in],
        glorot_uniform, no bias. Kept as in the PDF (unlike Sabour et al. 2017): (a) the gradient flows through the coefficients b (no stop_gradient);
        (b) the softmax of the coupling coefficients c is normalised over the OUTPUT capsule axis (axis=1). The u_hat product uses einsum (fix of error L5)."""

        def __init__(self, num_capsules, dim_capsule, routings=3, **kwargs):
            super().__init__(**kwargs)
            self.num_capsules = int(num_capsules)
            self.dim_capsule = int(dim_capsule)
            self.routings = int(routings)
            if self.num_capsules < 1 or self.dim_capsule < 1 or self.routings < 1:
                raise ValueError("num_capsules, dim_capsule, routings must be integers >= 1.")

        def build(self, input_shape):
            if len(input_shape) != 3 or input_shape[1] is None or input_shape[2] is None:
                raise ValueError(f"CapsuleLayer needs an input [B, N_in, D_in] with known N_in, D_in, got {tuple(input_shape)}.")
            self.input_num_capsules = int(input_shape[1])
            self.input_dim_capsule = int(input_shape[2])
            self.W = self.add_weight(name="W", shape=(self.num_capsules, self.input_num_capsules, self.dim_capsule, self.input_dim_capsule),
                                     initializer="glorot_uniform", trainable=True)
            super().build(input_shape)

        @staticmethod
        def squash(s):
            """squash(s) = |s|² / (1 + |s|²) · s / (|s| + ε); ε = keras.backend.epsilon() (1e-7)."""
            s_norm = tf.norm(s, axis=-1, keepdims=True)
            return s_norm ** 2 / (1 + s_norm ** 2) * s / (s_norm + keras.backend.epsilon())

        def predict_u_hat(self, inputs):
            """u_hat[b, j, i, :] = W[j, i] @ u[b, i, :]  →  [B, num_capsules, N_in, dim_capsule]  (L5: einsum instead of matmul)."""
            return tf.einsum("jidp,bip->bjid", self.W, inputs)

        def routing(self, u_hat):
            """Dynamic routing, `routings` rounds on u_hat [B, J, I, D]. Returns (outputs [B, J, D], list of c per round [B, J, I])."""
            b = tf.zeros_like(u_hat[..., 0])                       # [B, J, I]
            cs = []
            outputs = None
            for i in range(self.routings):
                c = tf.nn.softmax(b, axis=1)                       # normalised over the OUTPUT capsules (as in the PDF)
                cs.append(c)
                outputs = self.squash(tf.reduce_sum(c[..., None] * u_hat, axis=2))   # [B, J, D]
                if i < self.routings - 1:
                    b = b + tf.reduce_sum(u_hat * outputs[:, :, None, :], axis=-1)   # NO stop_gradient (as in the PDF)
            return outputs, cs

        def call(self, inputs):
            outputs, _ = self.routing(self.predict_u_hat(inputs))
            return outputs

        def compute_output_shape(self, input_shape):
            return (input_shape[0], self.num_capsules, self.dim_capsule)

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"num_capsules": self.num_capsules, "dim_capsule": self.dim_capsule, "routings": self.routings})
            return cfg
else:
    CapsuleLayer = None


def routing_numpy(u, W, routings=CAPS_ROUTINGS):
    """Pure NumPy reference (zenodo/checks._routing_numpy): u [B, I, P], W [J, I, D, P] → (v [B, J, D], u_hat [B, J, I, D], list of c)."""
    B, I, _P = u.shape
    J, _I, D, _P = W.shape
    u_hat = np.zeros((B, J, I, D), dtype=np.float64)
    for b in range(B):
        for j in range(J):
            for i in range(I):
                u_hat[b, j, i] = W[j, i].astype(np.float64) @ u[b, i].astype(np.float64)
    bb = np.zeros((B, J, I))
    cs = []
    v = None
    for r in range(routings):
        e = np.exp(bb - bb.max(axis=1, keepdims=True))
        cc = e / e.sum(axis=1, keepdims=True)                    # softmax over the OUTPUT capsule axis (axis=1)
        cs.append(cc)
        s = (cc[..., None] * u_hat).sum(axis=2)
        n = np.linalg.norm(s, axis=-1, keepdims=True)
        v = (n ** 2 / (1 + n ** 2)) * s / (n + 1e-7)
        if r < routings - 1:
            bb = bb + (u_hat * v[:, :, None, :]).sum(axis=-1)
    return v, u_hat, cs


# ===================================================== Model (zenodo/models.py) =====================================================
def build_model(n_classes, image_size=512, channels=1, with_malware_head=False):
    """Builds the CNN + Capsule exactly like zenodo/models.build_model(name="cnn_capsnet", mode="deepgray", input_size=S, input_channels=channels,
    heads=("family",), num_classes=n_classes). with_malware_head=True only to compare the parameter count with the table of the original package (2 heads).
    Returns a keras.Model: input (None, S, S, channels) float in [0, 1], output (None, n_classes) softmax (layer `family_output`)."""
    if tf is None:
        raise ImportError("Building the CNN + Capsule needs TensorFlow (CapsuleLayer uses tf.einsum / tf.norm); this machine has none")
    n_classes, image_size, channels = _validate_args(n_classes, image_size, channels)
    inputs = L.Input(shape=(image_size, image_size, channels), name="image")
    x = inputs
    for i, (f, k, s) in enumerate(CAPS_CONV, 1):
        x = L.Conv2D(f, k, activation="relu", padding="same", strides=s, name=f"conv{i}")(x)
    x = L.AveragePooling2D(pool_size=pool_d4(image_size), name="avgpool_d4")(x)      # D4: down to 8×8×128 = 8,192
    x = L.Flatten(name="flatten")(x)
    x = L.Dense(CAPS_DENSE, activation="relu", name="dense_caps_in")(x)
    x = L.Reshape((CAPS_IN_NUM, CAPS_IN_DIM), name="reshape_caps")(x)
    x = CapsuleLayer(num_capsules=CAPS_NUM, dim_capsule=CAPS_DIM, routings=CAPS_ROUTINGS, dtype="float32", name="capsule")(x)
    x = L.Flatten(name="flatten_caps")(x)
    x = L.Dense(DENSE_SHARED, activation="relu", name="shared_dense")(x)
    x = L.Dropout(DROPOUT, name="dropout")(x)
    if with_malware_head:                         # head order of the original package: malware then family
        malware = L.Dense(2, activation="softmax", dtype="float32", name="malware_output")(x)
        family = L.Dense(n_classes, activation="softmax", dtype="float32", name="family_output")(x)
        return keras.Model(inputs, [malware, family], name=f"{NAME}_deepgray_2_heads")
    family = L.Dense(n_classes, activation="softmax", dtype="float32", name="family_output")(x)
    return keras.Model(inputs, family, name=f"{NAME}_deepgray")


def count_params_analytic(n_classes, image_size=512, channels=1, with_malware_head=False):
    """Parameter count by FORMULA (zenodo/models.count_params_analytic, deepgray mode), without building the model."""
    n_classes, image_size, channels = _validate_args(n_classes, image_size, channels)
    conv = lambda kh, kw, n_in, n_out: kh * kw * n_in * n_out + n_out          # noqa: E731
    dense = lambda n_in, n_out: n_in * n_out + n_out                           # noqa: E731
    cnn = sum(conv(k[0], k[1], n_in, f) for (f, k, _s), n_in in zip(CAPS_CONV, (channels, CAPS_CONV[0][0], CAPS_CONV[1][0])))
    flat = _side_after_pool(image_size) ** 2 * CAPS_CONV[-1][0]
    caps = CAPS_NUM * CAPS_IN_NUM * CAPS_DIM * CAPS_IN_DIM
    return (cnn + dense(flat, CAPS_DENSE) + caps + dense(CAPS_NUM * CAPS_DIM, DENSE_SHARED) + dense(DENSE_SHARED, n_classes)
            + (dense(DENSE_SHARED, 2) if with_malware_head else 0))


def dense_after_flatten(image_size=512):
    """Parameter count of the Dense(1152) right after Flatten: 9,438,336 at 512 with D4 (the 224 original without D4: 1,849,689,216)."""
    return _side_after_pool(image_size) ** 2 * CAPS_CONV[-1][0] * CAPS_DENSE + CAPS_DENSE


def expected_shapes(n_classes, image_size=512, channels=1):
    """Output shape (without the batch axis) of every layer, exactly the table of check 3 of the original package (deepgray@512)."""
    n_classes, S, channels = _validate_args(n_classes, image_size, channels)
    S2 = math.ceil(S / 2)
    c = _side_after_pool(S)
    return [("image", (S, S, channels)), ("conv1", (S, S, CAPS_CONV[0][0])), ("conv2", (S2, S2, CAPS_CONV[1][0])),
            ("conv3", (S2, S2, CAPS_CONV[2][0])), ("avgpool_d4", (c, c, CAPS_CONV[2][0])), ("flatten", (c * c * CAPS_CONV[2][0],)),
            ("dense_caps_in", (CAPS_DENSE,)), ("reshape_caps", (CAPS_IN_NUM, CAPS_IN_DIM)), ("capsule", (CAPS_NUM, CAPS_DIM)),
            ("flatten_caps", (CAPS_NUM * CAPS_DIM,)), ("shared_dense", (DENSE_SHARED,)), ("dropout", (DENSE_SHARED,)),
            ("family_output", (n_classes,))]


def shape_table(model):
    """List of (layer name, type, output shape without batch, parameter count) of the model."""
    rows = []
    for layer in model.layers:
        out = layer.output
        shape = tuple(int(d) for d in out.shape[1:]) if not isinstance(out, (list, tuple)) else [tuple(int(d) for d in r.shape[1:]) for r in out]
        rows.append((layer.name, type(layer).__name__, shape, int(layer.count_params())))
    return rows


def tf32_info():
    """GPU in use, compute capability and the TF32 flag of TensorFlow. TF32 (10-bit mantissa for float32 matmul / einsum) is ENABLED by default
    in TensorFlow but only acts on GPUs of compute capability >= 8.0 (A100, L4, …); T4 (7.5) and CPUs are always true float32."""
    gpu = tf.config.list_physical_devices("GPU")
    details = tf.config.experimental.get_device_details(gpu[0]) if gpu else {}
    cc = details.get("compute_capability")
    flag = bool(tf.config.experimental.tensor_float_32_execution_enabled())
    return {"gpu": details.get("device_name", "no GPU"), "compute_capability": ".".join(map(str, cc)) if cc else None,
            "tf32_flag": flag, "tf32_effective": bool(flag and cc and cc[0] >= 8)}


def check_capsule(verbose=True):
    """Check 4 of the original package on the CapsuleLayer of this file: (1) einsum + 3 routing rounds = NumPy loop (difference < 1e-5);
    (2) squash: every output vector has length < 1 (even with the input × 30); (3) c sums to 1 over the output capsule axis in all 3 rounds;
    (4) the gradient of W is finite and DIFFERS from the stop_gradient variant (the gradient flows through b, as in the PDF). Returns a dict; raises AssertionError on failure.
    The comparison with NumPy is done in TRUE float32: on Ampere / Ada GPUs (A100, L4) TensorFlow uses TF32 for einsum by default, so
    u_hat differs from NumPy by about 1e-4 (simulation 2026-11-10: 1.10e-04 > 1e-5) -> TF32 is turned off during the check and the flag restored afterwards (training
    keeps the TensorFlow default); the returned dict carries gpu / compute_capability / tf32_effective to record the machine that trained."""
    info = tf32_info()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    try:
        result = _check_capsule_fp32(verbose, info)
    finally:
        tf.config.experimental.enable_tensor_float_32_execution(info["tf32_flag"])
    return result


def _check_capsule_fp32(verbose, info):
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(1)
    u = rng.normal(0, 1, (3, CAPS_IN_NUM, CAPS_IN_DIM)).astype(np.float32)
    layer = CapsuleLayer(CAPS_NUM, CAPS_DIM, CAPS_ROUTINGS, dtype="float32", name="cap_test")
    out = np.asarray(layer(u), dtype=np.float64)
    W = layer.W.numpy()
    v_ref, uh_ref, _cs_ref = routing_numpy(u, W, CAPS_ROUTINGS)
    uh = layer.predict_u_hat(tf.constant(u)).numpy()
    d1, d2 = float(np.abs(uh - uh_ref).max()), float(np.abs(out - v_ref).max())
    assert d1 < 1e-5 and d2 < 1e-5, f"CapsuleLayer differs from NumPy: u_hat {d1:.2e}, output {d2:.2e}"
    n = np.linalg.norm(out, axis=-1)
    n_big = np.linalg.norm(np.asarray(layer(u * 30), dtype=np.float64), axis=-1)
    assert (n < 1).all() and (n_big < 1).all() and float(n_big.max()) > 0.5, (n.max(), n_big.max())
    _v, cs = layer.routing(tf.constant(uh))
    dev = max(float(np.abs(c.numpy().sum(axis=1) - 1).max()) for c in cs)
    assert dev < 1e-6 and tuple(cs[0].shape) == (3, CAPS_NUM, CAPS_IN_NUM), dev
    ut = tf.constant(u)
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(layer(ut) ** 2)
    g = tape.gradient(loss, layer.W).numpy()

    def routing_sg(u_hat):
        b = tf.zeros_like(u_hat[..., 0])
        o = None
        for i in range(CAPS_ROUTINGS):
            c = tf.nn.softmax(b, axis=1)
            o = layer.squash(tf.reduce_sum(c[..., None] * u_hat, axis=2))
            if i < CAPS_ROUTINGS - 1:
                b = b + tf.reduce_sum(tf.stop_gradient(u_hat) * tf.stop_gradient(o)[:, :, None, :], axis=-1)
        return o

    with tf.GradientTape() as tape:
        loss2 = tf.reduce_sum(routing_sg(layer.predict_u_hat(ut)) ** 2)
    g2 = tape.gradient(loss2, layer.W).numpy()
    dg = float(np.abs(g - g2).max())
    assert np.isfinite(g).all() and dg > 1e-8, dg
    result = {"u_hat_vs_numpy": d1, "output_vs_numpy": d2, "max_length": float(n.max()), "max_length_x30": float(n_big.max()),
              "c_sum_deviation": dev, "gradient_vs_stop_gradient": dg, **info}
    if verbose:
        print(f"[PASS] CapsuleLayer: einsum + {CAPS_ROUTINGS} routing rounds = NumPy (difference u_hat {d1:.1e}, output {d2:.1e}; compared in true float32, "
              f"TF32 off during the comparison) · squash: largest output length {n.max():.4f} (input ×30: {n_big.max():.4f}) < 1 · c sums to 1 over the output capsules "
              f"(deviation {dev:.1e}) · the gradient flows through b (differs from stop_gradient by {dg:.1e})")
        print(f"       Machine: {info['gpu']}" + (f" (compute capability {info['compute_capability']})" if info["compute_capability"] else "")
              + f" · TensorFlow TF32 flag: {'on' if info['tf32_flag'] else 'off'} → training in 7c "
              + ("USES TF32 for float32 matmul / conv (TensorFlow default on Ampere / Ada GPUs; the paper trained on a T4, true float32)"
                 if info["tf32_effective"] else "runs in true float32 (this GPU / CPU has no TF32)"))
    return result


def check_architecture(n_classes, image_size=512, channels=1, verbose=True):
    """Builds the model and checks: (1) parameter count = formula; (2) shape of every layer = expected_shapes (table of check 3 of the original package);
    (3) the 2-head 8-class version = 9,998,730 of the original package; (4) the CapsuleLayer against NumPy (check_capsule).
    Returns a dict of results; raises AssertionError on failure (stops before spending GPU time)."""
    m = build_model(n_classes, image_size, channels)
    result = {"name": m.name, "params": int(m.count_params()), "params_formula": count_params_analytic(n_classes, image_size, channels)}
    assert result["params"] == result["params_formula"], result
    actual = [(t, s) for t, _, s, _ in shape_table(m)]
    expected = expected_shapes(n_classes, image_size, channels)
    assert actual == expected, f"shapes differ from the expected ones:\n{actual}\n{expected}"
    result["shapes_match"] = True
    m2 = build_model(8, 512, 1, with_malware_head=True)
    result["params_2_heads_8_classes"] = int(m2.count_params())
    assert result["params_2_heads_8_classes"] == REFERENCE_PARAMS == count_params_analytic(8, 512, 1, True), result
    del m, m2
    keras.backend.clear_session()
    if verbose:
        print(f"[PASS] {result['name']}: {result['params']:,} parameters = formula · shapes of {len(expected)} layers match the table of the original package · "
              f"2-head 8-class version = {result['params_2_heads_8_classes']:,} = table of the zenodo package ({REFERENCE_PARAMS:,}) · "
              f"Dense after Flatten {dense_after_flatten(image_size):,} (the 224 original without D4: 1,849,689,216)")
    result["capsule"] = check_capsule(verbose)
    return result


def print_shape_table(model):
    print(f"{model.name}: {model.count_params():,} parameters")
    print(f"  {'layer':<16}{'type':<18}{'output shape':<22}{'params':>12}")
    for name, kind, shape, n in shape_table(model):
        print(f"  {name:<16}{kind:<18}{str(shape):<22}{n:>12,}")


def compile_like_paper(model, lr=LR_PAPER):
    """zenodo/train_eval.compile_like_paper: Adam(lr), categorical_crossentropy, metric accuracy, jit_compile=False (single head)."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=float(lr)), loss=LOSS_PAPER, metrics=["accuracy"], jit_compile=False)
    return model


def describe():
    return (f"CNN + Capsule (Saxena & Das 2026): Conv 5×5 ({CAPS_CONV[0][0]}) → Conv 5×5 stride 2 ({CAPS_CONV[1][0]}) → Conv 3×3 ({CAPS_CONV[2][0]}) "
            f"→ AvgPool (D4, down to 8×8) → Dense {CAPS_DENSE} → Capsule {CAPS_NUM}×{CAPS_DIM} (routing {CAPS_ROUTINGS}) → Dense {DENSE_SHARED} → "
            f"Dropout {DROPOUT} → softmax · trained from scratch · Adam {LR_PAPER:g}, batch {BATCH_PAPER}, {EPOCHS_PAPER} fixed epochs, no callback")
