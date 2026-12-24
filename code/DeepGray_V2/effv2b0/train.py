"""Step ⑦ · Train the CNN = hand-built EfficientNetV2-B0 (backbone.py) + classification head, in two phases.

  1. Input images in [0, 1] (deepgray.image_loader); the ImageNet normalisation is inside the backbone (input_range="0_1"). No online augmentation:
     train was augmented in ⑥.
  2. Model = backbone(training=False) → GlobalAveragePooling → Dropout → Dense softmax (float32).
  3. Phase 1: backbone frozen, head only (Adam).
  4. Phase 2: backbone unfrozen from `unfreeze_from` (default block6a), BatchNorm still frozen, AdamW with a small lr + cosine decay.
  5. CategoricalCrossentropy loss with label smoothing; "balanced" class weight (w_c = N / (K·n_c)) applied as sample weights.
  6. Each phase stops early on the macro-F1 of the SELECTION SPLIT (`select_split`: "val" by default, "test", or None = run every epoch)
     and restores the weights of the best epoch.
Steps ⑧ ⑨ (prediction, metrics) live in deepgray/evaluate.py.
"""
import math
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support

from deepgray.image_loader import images_per_class, make_dataset
from deepgray.compat import L, keras, describe_environment, set_global_seed

from .backbone import build_efficientnetv2b0_backbone, print_compact_summary, set_trainable


def compute_class_weight(counts_per_class, kind="balanced"):
    """"balanced": w_c = N / (K · n_c) (classes with few images get a large weight; the image-weighted mean is 1); "none": all 1."""
    counts = np.asarray(counts_per_class, dtype=float)
    if kind in (None, "none"):
        return np.ones_like(counts)
    if kind == "balanced":
        return counts.sum() / (len(counts) * counts)
    raise ValueError(f"class_weight must be 'balanced' or 'none', got {kind!r}")


# ==================================================== Model ====================================================
def build_model(n_classes, weights="imagenet", image_size=512, dropout=0.3):
    """EfficientNetV2-B0 backbone (ImageNet weights, or 'none' = random) + classification head with n_classes classes.
    The backbone is called with training=False (BatchNorm in inference mode, stochastic depth off). Returns (model, backbone)."""
    backbone = build_efficientnetv2b0_backbone(input_shape=(image_size, image_size, 3),
                                               weights=None if weights in (None, "none") else weights, input_range="0_1")
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = backbone(inputs, training=False)
    x = L.GlobalAveragePooling2D(name="head_gap")(x)
    x = L.Dropout(dropout, name="head_dropout")(x)
    outputs = L.Dense(n_classes, activation="softmax", dtype="float32", name="head_softmax")(x)
    return keras.Model(inputs, outputs, name="effv2b0_classifier"), backbone


def summary(backbone):
    print_compact_summary(backbone)


# =================================================== Training ===================================================
def _predict_ds(model, ds):
    """(true labels, probabilities) of a dataset with one-hot labels (sample weights dropped if present)."""
    y, p = [], []
    for batch in ds:
        x, labels = batch[0], batch[1]
        y.append(np.asarray(labels).argmax(-1))
        p.append(np.asarray(model.predict_on_batch(x), dtype=np.float32))
    return np.concatenate(y), np.concatenate(p)


def _macro_f1(y, d, n_classes):
    return float(precision_recall_fscore_support(y, d, labels=range(n_classes), zero_division=0)[2].mean())


class MacroF1EarlyStopping(keras.callbacks.Callback):
    """After each epoch: macro-F1 on the selection split (written to logs['val_macro_f1']); stops when it has not improved for `patience` epochs;
    at the end of the phase restores the weights of the best epoch."""

    def __init__(self, ds_select, n_classes, patience, min_delta=1e-4):
        super().__init__()
        self.ds_select, self.n_classes, self.patience, self.min_delta = ds_select, n_classes, patience, min_delta
        self.best, self.best_epoch, self.best_weights, self.wait = -1.0, 0, None, 0

    def on_epoch_end(self, epoch, logs=None):
        y, p = _predict_ds(self.model, self.ds_select)
        f1 = _macro_f1(y, p.argmax(1), self.n_classes)
        if logs is not None:
            logs["val_macro_f1"] = f1
        if f1 > self.best + self.min_delta:
            self.best, self.best_epoch, self.wait = f1, epoch + 1, 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def _run_phase(model, ds_train, ds_select, epochs, optimizer, monitor, label_smoothing):
    """Re-compiles (mandatory after changing the trainable flags) then fits one phase; returns the history as a dict."""
    model.compile(optimizer=optimizer, loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
                  metrics=["accuracy"], jit_compile=False)
    h = model.fit(ds_train, validation_data=ds_select, epochs=epochs, callbacks=[monitor] if monitor else [],
                  shuffle=False, verbose=2)                 # shuffle=False: the train dataset reshuffles itself every epoch
    return h.history


def _collect_history(history, h, phase, t_phase):
    n = len(h["loss"])
    for e in range(n):
        row = {"phase": phase, "epoch": e + 1, "loss": float(h["loss"][e]), "acc": float(h["accuracy"][e])}
        if "val_loss" in h:
            row.update(select_loss=float(h["val_loss"][e]), select_acc=float(h["val_accuracy"][e]))
        if "val_macro_f1" in h:
            row["select_f1"] = float(h["val_macro_f1"][e])
        row["seconds"] = round(t_phase / n, 1)
        history.append(row)


def train(model, backbone, results_dir, classes, cfg):
    """Two-phase training on the PNGs of <results_dir>/images/train/ with the parameters of the Config `cfg` (see the top of the file).
    classes: class list in the output order of the model (must be alphabetical, like deepgray.image_loader).
    Returns a dict: history (per epoch: phase, loss, acc, [select_loss, select_acc, select_f1], seconds), phase_1, phase_2 (best epoch, F1),
    select_split, class_weight, seconds, environment."""
    set_global_seed(cfg.seed)
    ds_train, class_names = make_dataset(results_dir, "train", cfg.batch, cfg.image_size, cfg.seed)
    if list(class_names) != list(classes):
        raise ValueError(f"Class order of the images on disk {list(class_names)} differs from the model order {list(classes)}")
    n_classes = len(classes)
    counts = images_per_class(results_dir, "train").reindex(classes).to_numpy()
    w = compute_class_weight(counts, cfg.class_weight)
    w_tf = tf.constant(w, dtype=tf.float32)
    ds_train_w = ds_train.map(lambda x, y: (x, y, tf.gather(w_tf, tf.argmax(y, axis=-1))))
    select_split = cfg.select_split
    if select_split not in (None, "val", "test"):
        raise ValueError("select_split must be 'val', 'test' or None")
    ds_select = make_dataset(results_dir, select_split, cfg.batch, cfg.image_size, cfg.seed, shuffle=False)[0] if select_split else None
    print(f"{n_classes} classes · {int(counts.sum()):,} train images · class weight ({cfg.class_weight}): "
          + ", ".join(f"{l} = {v:.2f}" for l, v in zip(classes, w))
          + f" · epoch selection split: {select_split or 'none (every epoch runs)'} · {describe_environment()}", flush=True)
    history, result, t0 = [], {"select_split": select_split, "class_weight": w.tolist()}, time.time()

    # ---- Phase 1: backbone frozen, head only ----
    print(f"\n--- Phase 1: head only (Adam lr = {cfg.lr_phase_1:g}, at most {cfg.epochs_phase_1} epochs) ---", flush=True)
    t1 = time.time()
    set_trainable(backbone, "freeze_all")
    es1 = MacroF1EarlyStopping(ds_select, n_classes, cfg.patience_phase_1) if ds_select is not None else None
    h1 = _run_phase(model, ds_train_w, ds_select, cfg.epochs_phase_1, keras.optimizers.Adam(cfg.lr_phase_1), es1, cfg.label_smoothing)
    _collect_history(history, h1, 1, time.time() - t1)
    result["phase_1"] = {"epochs_run": len(h1["loss"]), "best_epoch": es1.best_epoch if es1 else len(h1["loss"]),
                         "best_select_f1": es1.best if es1 else None, "seconds": round(time.time() - t1, 1)}
    print(f"Phase 1 done: {result['phase_1']['epochs_run']}/{cfg.epochs_phase_1} epochs"
          + (f", best epoch {es1.best_epoch} (macro-F1 {select_split} = {es1.best:.4f}), its weights restored" if es1 else ""),
          flush=True)

    # ---- Phase 2: backbone unfrozen from unfreeze_from, AdamW with a small lr + cosine decay ----
    result["phase_2"] = None
    if cfg.epochs_phase_2 > 0:
        print(f"\n--- Phase 2: backbone unfrozen from {cfg.unfreeze_from} (AdamW lr = {cfg.lr_phase_2:g} cosine-decayed to ×{cfg.lr_final_ratio:g}, "
              f"weight decay {cfg.weight_decay:g}, at most {cfg.epochs_phase_2} epochs) ---", flush=True)
        t2 = time.time()
        set_trainable(backbone, f"unfreeze_from:{cfg.unfreeze_from}")
        n_steps = math.ceil(int(counts.sum()) / cfg.batch) * cfg.epochs_phase_2
        schedule = keras.optimizers.schedules.CosineDecay(cfg.lr_phase_2, n_steps, alpha=cfg.lr_final_ratio)
        es2 = MacroF1EarlyStopping(ds_select, n_classes, cfg.patience_phase_2) if ds_select is not None else None
        h2 = _run_phase(model, ds_train_w, ds_select, cfg.epochs_phase_2,
                        keras.optimizers.AdamW(learning_rate=schedule, weight_decay=cfg.weight_decay), es2, cfg.label_smoothing)
        _collect_history(history, h2, 2, time.time() - t2)
        result["phase_2"] = {"epochs_run": len(h2["loss"]), "best_epoch": es2.best_epoch if es2 else len(h2["loss"]),
                             "best_select_f1": es2.best if es2 else None, "seconds": round(time.time() - t2, 1)}
        print(f"Phase 2 done: {result['phase_2']['epochs_run']}/{cfg.epochs_phase_2} epochs"
              + (f", best epoch {es2.best_epoch} (macro-F1 {select_split} = {es2.best:.4f}), its weights restored" if es2 else ""),
              flush=True)
    result.update(history=history, seconds=round(time.time() - t0, 1), environment=describe_environment())
    return result
