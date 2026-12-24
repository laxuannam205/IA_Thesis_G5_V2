"""⑦ V7 COMPACT (package cnn_bilstm/model.py; the deepgray/cnn_bilstm.py of the original v7 verbatim, only the import line changed) · CNN + BiLSTM of Saxena & Das (2026) — "Model 3" of the manuscript
*Hierarchical Malware Detection, Family Identification, and Variant Attribution Using CNN-Based Hybrid Models on Grayscale Executable Images* (Zenodo DOI 10.5281/zenodo.18617994).

The architecture and the compile recipe are copied EXACTLY from the `zenodo/` package of the CollabZenodo_CNN_BiLSTM_AndDeepGrayPaper project (read-only copy `zenodo_goc/`
inside the original v7 project F:\DeepGray_Colab_v7_cnn_bilstm, 2026-11-09; not copied into the compact build): `models.build_model(mode="deepgray")`, `train_eval.compile_like_paper`, `config.py`.
That package imports ANOTHER `deepgray` package (ngonngu, tienich) with the same name as this one, so the two cannot be loaded together; this file contains what is needed, the layer names are kept
(conv1 … family_output) so it can be compared with the original (compared in the original v7 with test_v7_kien_truc.py: same parameter count, same shape per layer,
same weight shapes; the compact build re-checks with test_cnn_gon.py 7: formula, shapes, save / load, trial training).

Architecture (grayscale image S×S×1, values [0, 1]):
    3 × [Conv2D 3×3, relu, padding same (32 / 64 / 128 filters) → MaxPool 2×2] → Reshape ((S/8)², 128) → Bidirectional(LSTM 64)
    → Dropout 0.5 → Dense 128 relu → Dense softmax K classes (named `family_output`). No BatchNorm, no regularizer, trained from scratch.
    S = 512: a sequence of 4,096 steps. Parameters: 8 classes 1 head 209,032 · 5 classes 208,645 · table of the original package (8 classes + a 2-class benign/malware head) 209,290.
Paper protocol (section 4.6; zenodo/config.py): Adam lr 1e-4, loss categorical_crossentropy, batch 32, 50 epochs, NO callback (no early stopping,
no lr reduction, no class weight), evaluated model = after the last epoch. The training loop is in cnn_bilstm/train.py: train_like_paper.
Deviation codes of the original package that apply (same names as their deviations.json): D0 fixed seed, D1 512×512×1 images, D2 Reshape computed from the shape,
D3 a single `family` head (the benign/malware and subfamily heads dropped; on BODMAS benign is one of the 8 family classes), D5 tf.data, D7 evaluation by
macro-F1 / confusion matrix. v7 uses ONE head for both BODMAS and RawMal-TF to be measured on the same scale as effv2b0 (also a single softmax head).
"""
import numpy as np

try:
    from deepgray.compat import keras, L              # tf.keras (Colab: TF ≥ 2.16 → Keras 3), the same Keras as deepgray.image_loader
except ImportError:                                   # machine without TensorFlow: standalone Keras 3 (torch backend) — only to check the architecture
    import keras
    L = keras.layers

NAME = "cnn_bilstm"
FILTERS = (32, 64, 128)             # zenodo/config.py SMALL_CNN_FILTERS: Conv2D 3×3, relu, same → MaxPool 2×2, three times
KERNEL = (3, 3)                     # SMALL_CNN_KERNEL
LSTM_UNITS = 64                     # LSTM_UNITS
DROPOUT = 0.5                       # DROPOUT
DENSE_SHARED = 128                  # DENSE_SHARED
LR_PAPER = 1e-4                     # LEARNING_RATE (section 4.6 of the PDF)
EPOCHS_PAPER = 50                   # EPOCHS
BATCH_PAPER = 32                    # BATCH_SIZE
LOSS_PAPER = "categorical_crossentropy"   # LOSS
REFERENCE_PARAMS = 209_290          # EXPECTED_PARAMS_DEEPGRAY_512: 512×512×1, family 8 classes + malware 2 classes (table in the original notebook)


def sequence_length(image_size):
    """D2: number of steps of the sequence fed to the BiLSTM = (S/8)² after 3 MaxPool 2×2 (512 → 4,096; 224 → 784 = 28·28 hard-coded in the PDF)."""
    return (int(image_size) // 8) ** 2


def build_model(n_classes, image_size=512, channels=1, with_malware_head=False):
    """Builds the CNN + BiLSTM exactly like zenodo/models.build_model(name="cnn_bilstm", mode="deepgray", input_size=S, input_channels=channels,
    heads=("family",), num_classes=n_classes). with_malware_head=True only to compare the parameter count with the table of the original package (2 heads).
    Returns a keras.Model: input (None, S, S, channels) float in [0, 1], output (None, n_classes) softmax (layer `family_output`)."""
    image_size, channels, n_classes = int(image_size), int(channels), int(n_classes)
    if image_size < 16 or image_size % 16:
        raise ValueError(f"image_size must be a multiple of 16 (3 MaxPools), got {image_size}")
    if channels not in (1, 3):
        raise ValueError(f"channels must be 1 (paper) or 3, got {channels}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be ≥ 2, got {n_classes}")
    inputs = L.Input(shape=(image_size, image_size, channels), name="image")
    x = inputs
    for i, f in enumerate(FILTERS, 1):
        x = L.Conv2D(f, KERNEL, activation="relu", padding="same", name=f"conv{i}")(x)
        x = L.MaxPooling2D((2, 2), name=f"pool{i}")(x)
    x = L.Reshape((sequence_length(image_size), FILTERS[-1]), name="reshape_seq")(x)
    x = L.Bidirectional(L.LSTM(LSTM_UNITS, return_sequences=False), name="bilstm")(x)
    x = L.Dropout(DROPOUT, name="dropout")(x)
    x = L.Dense(DENSE_SHARED, activation="relu", name="shared_dense")(x)
    family = L.Dense(n_classes, activation="softmax", dtype="float32", name="family_output")(x)
    if with_malware_head:
        malware = L.Dense(2, activation="softmax", dtype="float32", name="malware_output")(x)
        return keras.Model(inputs, [malware, family], name=f"{NAME}_deepgray_2_heads")
    return keras.Model(inputs, family, name=f"{NAME}_deepgray")


def count_params_analytic(n_classes, image_size=512, channels=1, with_malware_head=False):
    """Parameter count by FORMULA (zenodo/models.count_params_analytic), without building the model; independent of image_size."""
    conv = lambda n_in, n_out: KERNEL[0] * KERNEL[1] * n_in * n_out + n_out          # noqa: E731
    dense = lambda n_in, n_out: n_in * n_out + n_out                             # noqa: E731
    cnn = conv(channels, FILTERS[0]) + conv(FILTERS[0], FILTERS[1]) + conv(FILTERS[1], FILTERS[2])
    lstm_one_way = 4 * (LSTM_UNITS * (FILTERS[2] + LSTM_UNITS) + LSTM_UNITS)   # kernel + recurrent + bias (1 bias vector, 4 gates)
    return cnn + 2 * lstm_one_way + dense(2 * LSTM_UNITS, DENSE_SHARED) + dense(DENSE_SHARED, n_classes) \
        + (dense(DENSE_SHARED, 2) if with_malware_head else 0)


def expected_shapes(n_classes, image_size=512, channels=1):
    """Output shape (without the batch axis) of every layer, exactly the `bang_mo_hinh` table of the original notebook."""
    S = int(image_size)
    return [("image", (S, S, channels)), ("conv1", (S, S, 32)), ("pool1", (S // 2, S // 2, 32)), ("conv2", (S // 2, S // 2, 64)),
            ("pool2", (S // 4, S // 4, 64)), ("conv3", (S // 4, S // 4, 128)), ("pool3", (S // 8, S // 8, 128)),
            ("reshape_seq", (sequence_length(S), 128)), ("bilstm", (2 * LSTM_UNITS,)), ("dropout", (2 * LSTM_UNITS,)),
            ("shared_dense", (DENSE_SHARED,)), ("family_output", (int(n_classes),))]


def shape_table(model):
    """List of (layer name, type, output shape without batch, parameter count) of the model."""
    rows = []
    for layer in model.layers:
        out = layer.output
        shape = tuple(int(d) for d in out.shape[1:]) if not isinstance(out, (list, tuple)) else [tuple(int(d) for d in r.shape[1:]) for r in out]
        rows.append((layer.name, type(layer).__name__, shape, int(layer.count_params())))
    return rows


def check_architecture(n_classes, image_size=512, channels=1, verbose=True):
    """Builds the model and checks: (1) parameter count = formula; (2) shape of every layer = expected_shapes; (3) the 2-head 8-class version = 209,290 of the original package.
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
    if verbose:
        print(f"[PASS] {m.name}: {result['params']:,} parameters = formula · shapes of {len(expected)} layers match the table of the original package · "
              f"2-head 8-class version = {result['params_2_heads_8_classes']:,} = table of the zenodo package ({REFERENCE_PARAMS:,})")
    return result


def print_shape_table(model):
    print(f"{model.name}: {model.count_params():,} parameters")
    print(f"  {'layer':<16}{'type':<16}{'output shape':<22}{'params':>10}")
    for name, kind, shape, n in shape_table(model):
        print(f"  {name:<16}{kind:<16}{str(shape):<22}{n:>10,}")


def compile_like_paper(model, lr=LR_PAPER):
    """zenodo/train_eval.compile_like_paper: Adam(lr), categorical_crossentropy, metric accuracy, jit_compile=False (single head)."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=float(lr)), loss=LOSS_PAPER, metrics=["accuracy"], jit_compile=False)
    return model


def describe():
    return (f"CNN + BiLSTM (Saxena & Das 2026): 3 × [Conv 3×3 ({'/'.join(map(str, FILTERS))}) → MaxPool] → BiLSTM({LSTM_UNITS}) → "
            f"Dropout {DROPOUT} → Dense {DENSE_SHARED} → softmax · trained from scratch · Adam {LR_PAPER:g}, batch {BATCH_PAPER}, "
            f"{EPOCHS_PAPER} fixed epochs, no callback")
