# -*- coding: utf-8 -*-
"""Training of EfficientNetV2-B0, evaluation on the test set and report export.

Only ONE model is used: the self-built EfficientNetV2-B0 backbone (effv2b0.backbone) plus a classification head.
By default (phase2_epochs=0) there is a single training stage with the backbone frozen, as in the paper; an optional
second stage that fine-tunes the backbone is available with phase2_epochs > 0 (step 4 below).

Workflow
--------
1. Data: images in <data_dir>/train|val|test (see effv2b0.data). No online augmentation because train was already
   augmented offline. Images enter on the [0, 1] scale and the backbone performs ImageNet normalization inside.
2. Head: GlobalAveragePooling -> (optional BatchNorm) -> Dropout -> Dense softmax float32.
3. Training: freeze the backbone, train only the head (Adam).
4. Optional (only if phase2_epochs > 0): unfreeze the backbone from one block (default block6a), still freezing every BN, AdamW with a small lr
   and cosine decay. It was measured that lr 1e-3 collapses the features when the whole backbone is unfrozen, so the default lr is 1e-4.
5. Loss: CategoricalCrossentropy with label smoothing; class imbalance is handled with class weights
   ("balanced": w_c = N / (K * n_c)) applied as sample weights in train. (There is no focal loss.)
6. Model selection by macro-F1 on the val set: each phase stops early on val macro-F1 and restores the
   weights of the best epoch. The test set is used only ONCE at the end and plays no part in model selection.
7. The backbone is always called with training=False (BN in inference mode, stochastic depth off).

Output (run folder): stage2_hyperparameters.md/.csv (every parameter with its description), training_config.json, data_statistics,
sample_images_train.png, backbone_summary, training_curves, test_evaluation, validation_evaluation, table1_test_results.csv,
f1_score_per_class_test.png, test_predictions.csv, stage2_report.md, best_model.keras, best_weights.weights.h5,
training_history.json.
"""
import json
import math
import platform
import shutil
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from deepgray.charts import SPLIT_LABELS
from deepgray.utils import DGError, clean_directory, flush_to_drive, markdown_table, sync_directory, sync_to_drive, write_file_list

from . import hyperparameters, report
from .backbone import build_efficientnetv2b0_backbone, set_trainable
from .compat import IS_KERAS3, KERAS_VERSION, L, keras, set_global_seed, set_mixed_precision
from .config import SEED
from .data import list_data, list_images, make_dataset


@dataclass
class TrainingConfig:
    """All hyperparameters of one training run (saved whole into training_config.json)."""
    data_dir: str = None                  # REQUIRED: the output_stage1 folder (containing train/val/test)
    results_dir: str = "results"          # parent folder of the runs (on Colab: a Drive path)
    run_name: str = None                  # None -> effv2b0_<date time>
    run_dir: str = None                   # overrides the run folder entirely (used internally for several seeds)
    seed: int = SEED
    image_size: tuple = (512, 512)
    batch_size: int = 16
    weights: str = "imagenet"             # "imagenet" or "none"
    dropout: float = 0.3
    head_bn: bool = False
    label_smoothing: float = 0.1
    class_weight: str = "balanced"        # "balanced" or "none"
    phase1_epochs: int = 10
    phase1_learning_rate: float = 1e-3
    phase1_patience: int = 3
    unfreeze_from: str = "block6a"        # a layer name, "blockN" or "blockNx" (see set_trainable)
    phase2_epochs: int = 0                # 0 = a single stage with a frozen backbone (as in the paper); > 0 adds a fine-tuning stage
    phase2_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    final_lr_ratio: float = 0.01          # cosine decay lowers the lr to lr * ratio at the end
    phase2_patience: int = 7
    mixed_precision: bool = False
    max_images_per_class: int = None      # only for a quick test run; leave None for real results
    show_sample_images: bool = True       # display the sample-image grid in the notebook (sample_images_train.png is saved either way)


# =====================================================================================
# Components
# =====================================================================================
def compute_class_weight(counts_per_class, kind="balanced"):
    """Class weights. "balanced": w_c = N / (K * n_c); "none": all ones.

    The fewer images a class has, the larger its weight; the mean weighted by the number of images is always 1.
    """
    counts = np.asarray(counts_per_class, dtype=float)
    if kind in (None, "none"):
        return np.ones_like(counts)
    if kind == "balanced":
        return counts.sum() / (len(counts) * counts)
    raise ValueError(f"class_weight must be 'balanced' or 'none', got {kind!r}")


def build_classifier(backbone, num_classes, dropout=0.3, head_bn=False):
    """Attach the classification head to the backbone.

    GlobalAveragePooling2D -> (BatchNormalization) -> Dropout -> Dense(softmax, float32).
    The backbone is called with training=False so its BN is always in inference mode. The head BN (if enabled)
    and the head Dropout still behave according to the training flag of fit.
    """
    inputs = keras.Input(shape=tuple(backbone.input_shape[1:]), name="image")
    x = backbone(inputs, training=False)
    x = L.GlobalAveragePooling2D(name="head_gap")(x)
    if head_bn:
        x = L.BatchNormalization(name="head_bn")(x)
    x = L.Dropout(dropout, name="head_dropout")(x)
    outputs = L.Dense(num_classes, activation="softmax", dtype="float32", name="head_softmax")(x)
    return keras.Model(inputs, outputs, name="effv2b0_classifier")


class MacroF1Monitor(keras.callbacks.Callback):
    """Compute the val macro-F1 after each epoch, stop early and restore the weights of the best epoch.

    Writes `val_macro_f1` into logs so it appears in the history. It tracks the best epoch and restores it at the end of the
    phase by itself, independent of how the EarlyStopping of each Keras version handles restore_best_weights.

    Args:
        ds_val: val dataset (not shuffled), one-hot or integer labels.
        num_classes: number of classes.
        patience: number of consecutive epochs without improvement before stopping.
        checkpoint_path: if given, save the weights (.weights.h5) whenever there is a better epoch (checkpoint).
        min_delta: minimum improvement to count as better.
    """

    def __init__(self, ds_val, num_classes, patience, checkpoint_path=None, min_delta=1e-4):
        super().__init__()
        self.ds_val, self.num_classes, self.patience = ds_val, num_classes, patience
        self.checkpoint_path, self.min_delta = checkpoint_path, min_delta
        self.best_score, self.best_epoch, self.stopped_epoch = -1.0, 0, None
        self.best_weights, self.epochs_without_improvement = None, 0

    def on_epoch_end(self, epoch, logs=None):
        y_true, y_pred, _ = report.predict_on_dataset(self.model, self.ds_val)
        f1 = report.compute_metrics(y_true, y_pred, self.num_classes)["macro_f1"]
        if logs is not None:
            logs["val_macro_f1"] = float(f1)
        if f1 > self.best_score + self.min_delta:
            self.best_score, self.best_epoch, self.epochs_without_improvement = f1, epoch + 1, 0
            self.best_weights = self.model.get_weights()
            if self.checkpoint_path:
                self.model.save_weights(str(self.checkpoint_path))
        else:
            self.epochs_without_improvement += 1
            if self.epochs_without_improvement >= self.patience:
                self.stopped_epoch = epoch + 1
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def _loss(cfg):
    return keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing)


def _run_phase(model, ds_train, ds_val, epochs, optimizer, monitor, cfg):
    """Compile again (mandatory after changing the trainable flags), then fit one phase; returns the history (dict)."""
    model.compile(optimizer=optimizer, loss=_loss(cfg), metrics=["accuracy"], jit_compile=False)
    # shuffle=False: the train dataset already shuffles itself (reshuffled every epoch); Keras 3 warns if it is True
    return model.fit(ds_train, validation_data=ds_val, epochs=epochs, callbacks=[monitor],
                     shuffle=False, verbose=2).history


def _make_run_dir(cfg):
    if cfg.run_dir:
        p = Path(cfg.run_dir)
    else:
        p = Path(cfg.results_dir) / (cfg.run_name or datetime.now().strftime("effv2b0_%Y%m%d_%H%M%S"))
    if p.exists() and any(p.iterdir()):
        raise FileExistsError(f"The results folder already has content: {p}\n"
                              "Change run_name or results_dir so that old results are not overwritten.")
    p.mkdir(parents=True, exist_ok=True)
    return p


# =====================================================================================
# Training one run
# =====================================================================================
def _interim_backup(backup, label):
    """Call `backup()` (sync the run folder to Drive) at the intermediate milestones. An error here only warns and does not stop the training
    (the final sync will try again and report an error if it still fails)."""
    if backup is None:
        return
    try:
        backup()
    except Exception as exc:   # noqa: BLE001: Drive can report many kinds of errors; hours of training must not die because of an interim backup
        print(f"⚠ Interim backup to Drive ({label}) did not succeed: {type(exc).__name__}: {exc}\n"
              "   Training continues; the final sync will try again.")


def _write_history(run_dir, histories):
    """training_history.json: figures of every epoch of the finished phases (written after each phase, so it survives an error halfway)."""
    data = {f"phase_{i + 1}": {k: [float(x) for x in v] for k, v in h.items()} for i, h in enumerate(histories)}
    (Path(run_dir) / "training_history.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def train(cfg=None, backup=None, **overrides):
    """Train, evaluate and export the whole report for ONE seed.

    Args:
        cfg: TrainingConfig (the default values are used when omitted).
        backup: a function without arguments, called after the parameters are written and after each phase to sync the run folder
            to Drive (see `train_and_save`); if the runtime is interrupted halfway, the finished part is still on Drive.
        **overrides: override individual fields of cfg, for example train(phase2_epochs=20, seed=1).
    Returns:
        dict: "run_dir", "config", "model", "class_names", "history" (list of the history of each phase),
        "test_results", "validation_results" (dicts of evaluate_predictions), "best_epoch".
    Raises:
        FileExistsError if the run folder already has content (old results are not overwritten).
        DataError if the data has the wrong structure; RuntimeError if the ImageNet weights cannot be loaded.
    """
    cfg = replace(cfg or TrainingConfig(), **overrides)
    if not cfg.data_dir:
        raise ValueError("data_dir was not specified (the output_stage1 folder).")
    if cfg.weights not in ("imagenet", "none"):
        raise ValueError(f"weights must be 'imagenet' or 'none', got {cfg.weights!r}")
    run_dir = _make_run_dir(cfg)
    t0 = time.time()
    keras.backend.clear_session()
    set_global_seed(cfg.seed)
    set_mixed_precision(cfg.mixed_precision)
    try:
        return _train_inner(cfg, run_dir, t0, backup)
    finally:
        set_mixed_precision(False)


def _train_inner(cfg, run_dir, t0, backup=None):
    print(f"=== Training EfficientNetV2-B0 | seed {cfg.seed} | results: {run_dir} ===")
    hyperparameters.write_stage2_parameters(run_dir, cfg)   # write the annotated parameters right at the start (they survive an error halfway)
    dataset_args = dict(data_dir=cfg.data_dir, batch_size=cfg.batch_size, image_size=cfg.image_size,
                        input_range="0_1", label_mode="onehot", seed=cfg.seed,
                        max_images_per_class=cfg.max_images_per_class)
    ds_train, class_names = make_dataset("train", **dataset_args)
    ds_val, _ = make_dataset("val", **dataset_args)
    ds_test, _ = make_dataset("test", **dataset_args)
    num_classes = len(class_names)
    _, train_labels, _ = list_images("train", cfg.data_dir, cfg.max_images_per_class)
    train_counts = np.bincount(train_labels, minlength=num_classes)
    class_weights = compute_class_weight(train_counts, cfg.class_weight)
    w_tf = tf.constant(class_weights, dtype=tf.float32)
    ds_train_w = ds_train.map(lambda x, y: (x, y, tf.gather(w_tf, tf.argmax(y, axis=-1))))
    print(f"{num_classes} classes, {int(train_counts.sum()):,} train images | class weight ({cfg.class_weight}): "
          + ", ".join(f"{t}={w:.2f}" for t, w in zip(class_names, class_weights)))
    report.data_statistics(cfg.data_dir, save_to=run_dir)
    report.show_sample_images(cfg.data_dir, split="train", num_images=4, seed=cfg.seed, save_to=run_dir,
                              show=cfg.show_sample_images)

    h, w = cfg.image_size
    try:
        backbone = build_efficientnetv2b0_backbone(
            input_shape=(h, w, 3), weights=None if cfg.weights == "none" else "imagenet", input_range="0_1")
    except Exception as e:
        raise RuntimeError(
            f"Could not load the ImageNet weights ({type(e).__name__}: {str(e).splitlines()[0][:150]}). "
            "Check the network and run again, or download efficientnetv2-b0_notop.h5 by hand. Use weights='none' only "
            "if you deliberately want to train from scratch: the results will be very different from transfer learning.") from e
    report.backbone_table(backbone, save_to=run_dir)
    model = build_classifier(backbone, num_classes, cfg.dropout, cfg.head_bn)
    _interim_backup(backup, "parameters and data statistics")

    # ---- Freeze the backbone, train the head (Phase 1 when a second stage is enabled) ----
    two_phase = cfg.phase2_epochs > 0
    t1 = time.time()
    print(f"\n--- {'Phase 1: training the head only' if two_phase else 'Training: backbone frozen, only the head is trained'}"
          f" (Adam lr={cfg.phase1_learning_rate:g}) ---")
    set_trainable(backbone, "freeze_all")
    monitor_1 = MacroF1Monitor(ds_val, num_classes, cfg.phase1_patience,
                               run_dir / "checkpoint_phase_1.weights.h5")
    history_1 = _run_phase(model, ds_train_w, ds_val, cfg.phase1_epochs,
                           keras.optimizers.Adam(cfg.phase1_learning_rate), monitor_1, cfg)
    time_1 = time.time() - t1
    print(f"{'Phase 1' if two_phase else 'Training'} finished: {len(history_1['loss'])}/{cfg.phase1_epochs} epochs, best at epoch "
          f"{monitor_1.best_epoch} (val macro-F1 {monitor_1.best_score:.4f}), those weights were restored.")
    _write_history(run_dir, [history_1])
    _interim_backup(backup, "after phase 1" if two_phase else "after training")

    # ---- Optional second stage: unfreeze the backbone from cfg.unfreeze_from, small lr, cosine decay ----
    history_2, monitor_2, time_2 = None, None, 0.0
    if two_phase:
        t2 = time.time()
        print(f"\n--- Phase 2: unfreezing from {cfg.unfreeze_from} (AdamW lr={cfg.phase2_learning_rate:g}, cosine decay) ---")
        set_trainable(backbone, f"unfreeze_from:{cfg.unfreeze_from}")
        total_steps = math.ceil(int(train_counts.sum()) / cfg.batch_size) * cfg.phase2_epochs
        lr_schedule = keras.optimizers.schedules.CosineDecay(cfg.phase2_learning_rate, total_steps, alpha=cfg.final_lr_ratio)
        monitor_2 = MacroF1Monitor(ds_val, num_classes, cfg.phase2_patience,
                                   run_dir / "checkpoint_phase_2.weights.h5")
        history_2 = _run_phase(
            model, ds_train_w, ds_val, cfg.phase2_epochs,
            keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=cfg.weight_decay), monitor_2, cfg)
        time_2 = time.time() - t2
        print(f"Phase 2 finished: {len(history_2['loss'])}/{cfg.phase2_epochs} epochs, best at epoch "
              f"{monitor_2.best_epoch} (val macro-F1 {monitor_2.best_score:.4f}), those weights were restored.")

    # ---- Training curves ----
    histories = [history_1] + ([history_2] if history_2 else [])
    _write_history(run_dir, histories)
    if two_phase:   # with a single stage the backup after training was already made above
        _interim_backup(backup, "after phase 2")
    phase_names = ["Phase 1 (head)", f"Phase 2 (unfrozen from {cfg.unfreeze_from})"][:len(histories)]
    report.plot_training_curves(histories, phase_names=phase_names, save_to=run_dir)

    # ---- Evaluation: val for reference, test is the main result (used once) ----
    print("\n--- Evaluation on the validation set (already used to select the model) ---")
    yt_v, yp_v, _ = report.predict_on_dataset(model, ds_val)
    val_results = report.evaluate_predictions(yt_v, yp_v, class_names, save_to=run_dir, draw=False, file_name="validation_evaluation")
    print("\n--- Evaluation on the TEST set (main result) ---")
    yt, yp, pr = report.predict_on_dataset(model, ds_test)
    test_results = report.evaluate_predictions(yt, yp, class_names, save_to=run_dir, file_name="test_evaluation")
    table1 = report.table1_results(test_results, save_to=run_dir)
    report.plot_f1_per_class(test_results["table"], "test", save_to=run_dir)

    # ---- Prediction for every test image (to look at the misclassified images) ----
    paths, test_labels, _ = list_images("test", cfg.data_dir, cfg.max_images_per_class)
    paths = [Path(p).relative_to(cfg.data_dir).as_posix() for p in paths]   # relative to data_dir: still correct when copied to another machine
    if not np.array_equal(np.asarray(test_labels), yt):
        raise RuntimeError("The order of the test images does not match the order of the predictions; test_predictions.csv cannot be written.")
    predictions = pd.DataFrame({"image_path": paths, "true_label": [class_names[i] for i in yt],
                                "predicted_label": [class_names[i] for i in yp], "correct": yt == yp,
                                "predicted_probability": pr.max(axis=1)})
    for i, name in enumerate(class_names):
        predictions[f"prob_{name}"] = pr[:, i]
    predictions.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # ---- Save the model ----
    model.save(str(run_dir / "best_model.keras"))
    model.save_weights(str(run_dir / "best_weights.weights.h5"))
    for temp_name in ("checkpoint_phase_1.weights.h5", "checkpoint_phase_2.weights.h5"):
        (run_dir / temp_name).unlink(missing_ok=True)     # redundant now that the final weights exist

    # ---- Configuration + report ----
    # the second stage only appears in the results when it was enabled
    best_epoch = {"phase_1": monitor_1.best_epoch}
    if two_phase:
        best_epoch["phase_2"] = monitor_2.best_epoch
    total_seconds = time.time() - t0
    gpu = [d.name for d in tf.config.list_physical_devices("GPU")]
    info = {
        "config": {k: v for k, v in asdict(cfg).items() if two_phase or k not in hyperparameters.PHASE2_FIELDS},
        "class_names": class_names, "train_images_per_class": train_counts.tolist(),
        "class_weight": class_weights.tolist(),
        "epochs_run": {"phase_1": len(history_1["loss"]),
                       **({"phase_2": len(history_2["loss"])} if two_phase else {})},
        "best_epoch": best_epoch,
        "best_validation_macro_f1": {"phase_1": monitor_1.best_score,
                                     **({"phase_2": monitor_2.best_score} if two_phase else {})},
        "test_results": {"accuracy": test_results["accuracy"], "macro_f1": test_results["macro_f1"]},
        "validation_results": {"accuracy": val_results["accuracy"], "macro_f1": val_results["macro_f1"]},
        "time_seconds": {"phase_1": round(time_1, 1), **({"phase_2": round(time_2, 1)} if two_phase else {}),
                         "total": round(total_seconds, 1)},
        "environment": {"tensorflow": tf.__version__, "keras": KERAS_VERSION, "keras3": IS_KERAS3,
                        "python": platform.python_version(), "gpu": gpu or None,
                        "timestamp": datetime.now().isoformat(timespec="seconds")},
    }
    (run_dir / "training_config.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(run_dir, cfg, info, table1, test_results, val_results, class_names)
    print(f"\nDone in {total_seconds / 60:.1f} minutes. Test results: accuracy {test_results['accuracy']:.4f}, "
          f"macro-F1 {test_results['macro_f1']:.4f}. Report: {run_dir / 'stage2_report.md'}")
    return {"run_dir": run_dir, "config": cfg, "model": model, "class_names": class_names,
            "history": histories, "test_results": test_results, "validation_results": val_results,
            "best_epoch": best_epoch}


def _write_report(run_dir, cfg, info, table1, test_results, val_results, class_names):
    """Write stage2_report.md: a human-readable summary, with tables and links to the figures."""
    files, _ = list_data(cfg.data_dir)
    image_counts = pd.DataFrame({s: [len(files[s][c]) for c in class_names] for s in ("train", "val", "test")},
                                index=pd.Index(class_names, name="Class"))
    image_counts["Total"] = image_counts.sum(axis=1)
    image_counts = image_counts.rename(columns=SPLIT_LABELS)
    two_phase = cfg.phase2_epochs > 0
    fields = {"Seed": cfg.seed, "Image size": cfg.image_size, "Batch size": cfg.batch_size,
              "Initial weights": cfg.weights, "Head dropout rate": cfg.dropout, "BatchNorm in head": cfg.head_bn,
              "Label smoothing": cfg.label_smoothing, "Class weights": cfg.class_weight}
    if two_phase:
        fields["Training phase 1"] = (f"Adam, learning rate {cfg.phase1_learning_rate:g}, up to {cfg.phase1_epochs} epoch(s), "
                                      f"patience {cfg.phase1_patience}")
        fields["Training phase 2"] = (f"AdamW, learning rate {cfg.phase2_learning_rate:g} (cosine decay to {cfg.final_lr_ratio:g}x), "
                                      f"unfreeze from {cfg.unfreeze_from}, weight decay {cfg.weight_decay:g}, "
                                      f"up to {cfg.phase2_epochs} epoch(s), patience {cfg.phase2_patience}")
    else:
        fields["Training"] = (f"Adam, learning rate {cfg.phase1_learning_rate:g}, backbone frozen (only the head is trained), "
                              f"up to {cfg.phase1_epochs} epoch(s), patience {cfg.phase1_patience}")
    fields["Mixed precision"] = cfg.mixed_precision
    quick_note = (f"\n> **Note: this is a QUICK TEST run** (limited to {cfg.max_images_per_class} images per class). "
                  "Do not use these numbers as results.\n") if cfg.max_images_per_class else ""
    env, seconds, best = info["environment"], info["time_seconds"], info["best_epoch"]
    md = [
        "# EfficientNetV2B0 Training Report", quick_note,
        f"- Timestamp: {env['timestamp']} | total time {seconds['total'] / 60:.1f} min | GPU: {env['gpu'] or 'none (CPU)'}",
        f"- TensorFlow {env['tensorflow']}, Keras {env['keras']}, Python {env['python']}",
        "\n## Data\n", markdown_table(image_counts, 0),
        "\n## Configuration\n",
        "| Parameter | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in fields.items()),
        "\n## Training\n",
        f"- {'Phase 1 (head training)' if two_phase else 'Training (backbone frozen, head only)'}: ran "
        f"{info['epochs_run']['phase_1']}/{cfg.phase1_epochs} epoch(s), best at epoch "
        f"{best['phase_1']} (validation macro-F1 {info['best_validation_macro_f1']['phase_1']:.4f}).",
    ]
    if two_phase:
        md.append(f"- Phase 2 (fine-tuning): ran {info['epochs_run']['phase_2']}/{cfg.phase2_epochs} epoch(s), best at epoch "
                  f"{best['phase_2']} (validation macro-F1 {info['best_validation_macro_f1']['phase_2']:.4f}).")
    md += ["- The final model uses the weights of the epoch with the highest validation macro-F1" + (" in the last phase." if two_phase else "."),
           "- The training loss includes label smoothing and class weights, whereas the validation loss has no class weights, so the two loss "
           "curves are not directly comparable in absolute value. Validation macro-F1 is used for model selection.",
           "\n![Training curves](training_curves.png)\n",
           "\n## Results on the TEST set (Table 1 format)\n", markdown_table(table1),
           "\nWeighted Recall always equals Accuracy (a mathematical property).\n",
           "![Confusion Matrix](test_evaluation.png)\n", "![F1 Score per class](f1_score_per_class_test.png)\n",
           "\n## Per-class metrics (test)\n", markdown_table(test_results["table"], 3),
           "\n## Validation set (used for model selection, for reference only)\n\n"
           f"Accuracy {val_results['accuracy']:.4f}, macro-F1 {val_results['macro_f1']:.4f}.\n",
           "\n## Notes on reading the results\n",
           "- The test set is used only once at the end and plays no part in selecting the model or the hyperparameters.",
           "- Results vary with the seed; a single run is not enough to conclude small differences. Run several seeds and report "
           "the mean and standard deviation.",
           "- If train/validation/test were not split by source file before offline Data Augmentation, the results may be inflated (leakage).",
           "- Per-image test predictions and probabilities are in `test_predictions.csv`.",
           "- Every hyperparameter with its description: `stage2_hyperparameters.md`; the values used and the best epochs: `training_config.json`."]
    (Path(run_dir) / "stage2_report.md").write_text("\n".join(md), encoding="utf-8")


# =====================================================================================
# Several seeds
# =====================================================================================
def train_multi_seed(cfg=None, seeds=(42, 43, 44), backup=None, **overrides):
    """Run `train` for several seeds, then summarize the mean and standard deviation on the test set.

    Each seed is saved in <run folder>/seed_<seed>/. The shared run folder additionally holds
    multi_seed_summary.csv/.png and multi_seed_report.md.
    backup: as in `train` (syncs the whole shared run folder), and it is also called after each seed finishes.

    Returns:
        dict: "run_dir", "results" (list of the results of each seed), "summary" (DataFrame).
    """
    cfg = replace(cfg or TrainingConfig(), **overrides)
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"The seeds must be different, got {seeds}")
    root = Path(cfg.run_dir) if cfg.run_dir else (
        Path(cfg.results_dir) / (cfg.run_name or datetime.now().strftime("effv2b0_%Y%m%d_%H%M%S")))
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"The results folder already has content: {root}")
    results = []
    for sd in seeds:
        r = train(cfg, backup=backup, seed=sd, run_dir=str(root / f"seed_{sd}"))
        r.pop("model")                       # free memory between seeds
        results.append(r)
        _interim_backup(backup, f"seed {sd} finished")
    test_results = [r["test_results"] for r in results]
    summary = report.multi_seed_summary(test_results, seeds, save_to=root)
    _write_multi_seed_report(root, seeds, summary)
    print(f"\nSummary of {len(seeds)} seeds: {root}")
    return {"run_dir": root, "results": results, "summary": summary}


def _write_multi_seed_report(run_dir, seeds, summary):
    md = ["# Multi-seed summary (test set)\n", f"Seed: {seeds}\n", markdown_table(summary),
          "\n![Summary](multi_seed_summary.png)\n" if len(seeds) > 1 else "",
          "\nDetailed reports for each seed are in the `seed_<seed>/` folders."]
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "multi_seed_report.md").write_text("\n".join(md), encoding="utf-8")


# =====================================================================================
# Train + save to Drive (without losing or mixing results)
# =====================================================================================
COMPLETE_MARKER = "COMPLETE.json"   # only written to Drive AFTER every file was copied and verified


def run_is_complete(folder):
    """Does the results folder already hold a FINISHED run? It has COMPLETE.json; or (older results that do not have that file yet) the
    training_config.json of one seed / the multi_seed_summary.csv of several seeds."""
    p = Path(folder)
    return any((p / t).exists() for t in (COMPLETE_MARKER, "training_config.json", "multi_seed_summary.csv"))


def train_and_save(cfg, drive_dest=None, seeds=None, overwrite=False, workers=6):
    """Train on the local disk (`cfg.results_dir/<run_name>`) and then save to `drive_dest`; returns the result of `train`
    (or `train_multi_seed` if `seeds` is given). `drive_dest=None`: run on the local disk only (a test run).

    How it differs from a single final sync:
    - Intermediate syncs (after the parameters are written, after each phase, after each seed): if the runtime is interrupted, the finished part is still on Drive.
    - On an error or an interruption halfway it still tries to save the part that exists (not marked complete) and only then reports the original error.
    - Every copied file is size-checked; a file with the same size but different content (weights, CSV, JSON of an earlier run) is overwritten.
    - Only at the very end are file_list.csv (size + SHA-256 of each file) and COMPLETE.json (the marker, written last) created.
    - A destination that already holds a COMPLETE run is refused unless overwrite=True; an unfinished one (without the marker) is replaced.
    """
    local = Path(cfg.results_dir) / cfg.run_name
    backup, dest = None, None
    if drive_dest is not None:
        dest = Path(drive_dest)
        if run_is_complete(dest) and not overwrite:
            raise FileExistsError(f"{dest} already holds the results of a completed run. Change RUN_NAME, or set "
                                  "OVERWRITE_RUN = True to replace it.")
        if dest.exists() and any(dest.iterdir()):
            print(f"Note: {dest} already has content ({'a completed run, it will be replaced' if run_is_complete(dest) else 'an earlier unfinished run, it will be replaced'}).")
        (dest / COMPLETE_MARKER).unlink(missing_ok=True)       # from now on the copy on Drive is no longer considered complete

        def interim_backup():
            sync_directory(local, dest, workers=workers, exclude=(COMPLETE_MARKER,), description="Interim backup to Drive")

        backup = interim_backup

    clean_directory(local, allowed=[cfg.results_dir])      # local scratch area: delete old results with the same name
    try:
        results = train_multi_seed(cfg, seeds=seeds, backup=backup) if seeds else train(cfg, backup=backup)
    except BaseException:
        if dest is not None:
            try:
                sync_directory(local, dest, workers=workers, exclude=(COMPLETE_MARKER,), description="Saving the existing part to Drive")
                print(f"⚠ The run stopped halfway. The part that exists was saved in {dest} (not marked complete).")
            except Exception as exc:   # noqa: BLE001: the original training error must not be hidden
                print(f"⚠ Could not save the existing part to Drive: {type(exc).__name__}: {exc}")
        raise
    if dest is not None:
        n_files, total_bytes = write_file_list(local)
        # copy, wait for Drive to upload everything to the real Drive, remount, verify the real copy (copy again if Drive dropped files): only then mark complete
        sync_result = sync_to_drive([(local, dest, (COMPLETE_MARKER,))], workers=workers, description="Syncing results to Drive")
        marker = {"complete": True, "run_name": cfg.run_name, "seeds": list(seeds) if seeds else [cfg.seed],
                  "num_files": n_files, "total_bytes": total_bytes, "timestamp": datetime.now().isoformat(timespec="seconds"),
                  "note": "file_list.csv lists the size and SHA-256 of every file; this file is written LAST, once every file is on Drive."}
        (local / COMPLETE_MARKER).write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
        for _ in range(3):   # even the marker file must reach the real Drive (we must not redo the whole training because 1 KB was dropped)
            shutil.copyfile(local / COMPLETE_MARKER, dest / COMPLETE_MARKER)
            if not flush_to_drive():   # outside Colab: an ordinary disk writes synchronously, copying is enough
                break
            if (dest / COMPLETE_MARKER).is_file() and (dest / COMPLETE_MARKER).stat().st_size == (local / COMPLETE_MARKER).stat().st_size:
                break
        else:
            raise DGError("DG-IO-004", f"{COMPLETE_MARKER} did not reach the real Drive at {dest} after 3 attempts.",
                          "Every other file is complete (verified). Check the Drive free space and copy this file by hand, or set OVERWRITE_RUN = True and run again.")
        print(f"✔ Results saved on Drive: {dest} ({n_files:,} files, {total_bytes / 2**20:,.0f} MiB), the size of every file was verified"
              + (f" on the REAL copy of Drive (after Drive finished uploading; {sync_result['repaired']:,} files copied again)" if sync_result["confirmed"] else "")
              + "; file_list.csv holds the SHA-256 for an integrity check.")
    return results
