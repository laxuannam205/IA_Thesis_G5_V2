"""Step ⑦ · CNN + Capsule trained with the PAPER PROTOCOL (Saxena & Das 2026, section 4.6; zenodo/train_eval.py), v8 compact.
`train_like_paper`, `LogMacroF1`, `SaveEveryEpoch`, `_write_json` are the deepgray/cnn.py of the original v7 / v8 (2026-11-09 / 10) verbatim, except the line that takes the
model module (`mod = md`: this package has a single CNN); `_predict_ds`, `_macro_f1` as in effv2b0/train.py of v6 compact.

  1. compile Adam(lr_paper) + categorical_crossentropy; fit exactly epochs_paper epochs, batch cfg.batch; train reshuffled every epoch from the seed (tf.data).
  2. NO intervening callback: no early stopping, no lr reduction, no class weight, no label smoothing. The returned model = after the last epoch.
  3. The split cfg.select_split ("val", ⑧) is only predicted after every epoch to DRAW the learning curves (LogMacroF1 writes logs['val_macro_f1']); the test split (⑨) is never used.
  4. One technical difference from the original zenodo package: SaveEveryEpoch saves the model being trained (Adam state included) + the history to <save_dir>/ckpt_training/ after EVERY epoch;
     a re-run with the same configuration (cfg.resume_training) resumes from the next epoch; once finished, model_training_done.keras is kept so that ⑧ ⑨ ✅ can be re-run without retraining.
     A run that RE-BUILDS the images in ① → ⑥ (notebook MODE = "full_run", run_pipeline.py with all 9 steps) calls clear_checkpoint() before training: the ckpt_training/ of the previous
     run is dropped, so ⑦ trains from scratch; only MODE = "resume_training" (or running ⑦ alone on existing images) resumes. This function is new in the compact build (2026-11-13).
Image input: deepgray.image_loader (channels = cfg.image_channels = 1). Steps ⑧ ⑨: deepgray/evaluate.py.
"""
import json
import os
import pathlib
import time

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from deepgray.image_loader import images_per_class, make_dataset
from deepgray.compat import keras, describe_environment, set_global_seed

from . import model as md            # loads the model module (also registers CapsuleLayer with Keras before load_model of a checkpoint)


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


class LogMacroF1(keras.callbacks.Callback):
    """After each epoch: macro-F1 on the monitored split -> logs['val_macro_f1'] ONLY to draw the learning curves. No early stopping, no weight restoring
    (unlike MacroF1EarlyStopping of v5 / v6): the paper protocol has no callback that intervenes in training."""

    def __init__(self, ds_monitor, n_classes):
        super().__init__()
        self.ds_monitor, self.n_classes = ds_monitor, n_classes

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            y, p = _predict_ds(self.model, self.ds_monitor)
            logs["val_macro_f1"] = _macro_f1(y, p.argmax(1), self.n_classes)


def _write_json(path, content):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class SaveEveryEpoch(keras.callbacks.Callback):
    """After each epoch: appends one history row (phase, epoch, loss, acc, loss / acc / macro-F1 of the monitored split, seconds), saves the model BEING TRAINED
    (Adam state included) and the history to the checkpoint folder. Re-running cell 7c after a Colab disconnection resumes from the next epoch (train_like_paper).
    A backup only: it changes nothing in the training. (The original zenodo package only writes history.json per epoch, the weights at the end.)"""

    def __init__(self, model_file, history_file, history, header):
        super().__init__()
        self.model_file, self.history_file, self.history, self.header, self.t0 = model_file, history_file, history, header, time.time()

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        row = {"phase": 1, "epoch": epoch + 1, "loss": float(logs["loss"]), "acc": float(logs["accuracy"])}
        if "val_loss" in logs:
            row.update(select_loss=float(logs["val_loss"]), select_acc=float(logs["val_accuracy"]))
        if "val_macro_f1" in logs:
            row["select_f1"] = float(logs["val_macro_f1"])
        row["seconds"] = round(time.time() - self.t0, 1)
        self.history.append(row)
        self.model_file.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.model_file))
        _write_json(self.history_file, {**self.header, "history": self.history})


def train_like_paper(model, image_dir, classes, cfg, save_dir=None):
    """V8 COMPACT · ⑦ with the PAPER PROTOCOL (Saxena & Das 2026, section 4.6; zenodo/train_eval.py): compile Adam(lr_paper) +
    categorical_crossentropy, fit exactly epochs_paper epochs with batch cfg.batch, NO intervening callback (no early stopping, no lr reduction,
    no class weight, no label smoothing), returned model = after the last epoch. Train reshuffled every epoch from the seed (tf.data).
    The split `cfg.select_split` ("val", ⑧) is only predicted after every epoch to DRAW the learning curves (loss / acc / macro-F1), no epoch selection;
    the test split (⑨) is never used. After every epoch the model + history are checkpointed to <save_dir>/ckpt_training/ (save_dir = the results folder on
    Drive); a re-run with cfg.resume_training = True and the same configuration resumes from the next epoch (the train shuffle order is recomputed from the seed, so
    it is not exactly identical to an uninterrupted run; recorded in the result as `resumed`). Once finished, model_training_done.keras is saved there so that ✅ / ⑧ ⑨
    can be re-run without retraining. Returns (model, result) — result has the same structure as `train` (history, phase_1, phase_2 = None, seconds, environment)
    plus protocol = "paper", selected_epoch = the last epoch."""
    mod = md                                          # model module of this package: compile_like_paper, LOSS_PAPER
    set_global_seed(cfg.seed)
    channels = int(getattr(cfg, "image_channels", 1))
    ds_train, class_names = make_dataset(image_dir, "train", cfg.batch, cfg.image_size, cfg.seed, channels=channels)
    if list(class_names) != list(classes):
        raise ValueError(f"Class order of the images on disk {list(class_names)} differs from the model order {list(classes)}")
    n_classes = len(classes)
    counts = images_per_class(image_dir, "train").reindex(classes).to_numpy()
    monitor_split = cfg.select_split
    if monitor_split not in (None, "val", "test"):
        raise ValueError("select_split must be 'val', 'test' or None")
    ds_monitor = make_dataset(image_dir, monitor_split, cfg.batch, cfg.image_size, cfg.seed, shuffle=False, channels=channels)[0] if monitor_split else None
    epochs, lr = int(cfg.epochs_paper), float(cfg.lr_paper)
    ckpt = pathlib.Path(save_dir or image_dir) / "ckpt_training"
    if not ckpt.exists() and (ckpt.parent / "ckpt_7_2").exists():         # checkpoint folder of a run started before the step renumbering of 2026-11-24
        ckpt = ckpt.parent / "ckpt_7_2"
    ckpt_model, ckpt_history, ckpt_done = ckpt / "model_in_progress.keras", ckpt / "history_in_progress.json", ckpt / "model_training_done.keras"
    if not ckpt_done.is_file() and (ckpt / "model_7_2_done.keras").is_file():  # finished-model file of such a run
        ckpt_done = ckpt / "model_7_2_done.keras"
    header = {"protocol": "paper", "model": cfg.model, "n_classes": n_classes, "classes": list(classes), "image_size": int(cfg.image_size),
              "channels": channels, "batch": int(cfg.batch), "epochs": epochs, "lr": lr, "seed": int(cfg.seed), "monitor_split": monitor_split}
    history, start, resumed = [], 0, None
    if bool(getattr(cfg, "resume_training", True)) and ckpt_history.is_file():
        saved = json.loads(ckpt_history.read_text(encoding="utf-8"))
        if all(saved.get(k) == v for k, v in header.items()):
            if ckpt_done.is_file() and len(saved["history"]) == epochs:
                model, history, start, resumed = keras.models.load_model(str(ckpt_done)), saved["history"], epochs, "finished in a previous session"
                print(f"↻ All {epochs} epochs were finished in a previous session ({ckpt_done}): model reloaded, NOT retrained. "
                      f"To retrain from scratch: resume_training = False or delete the folder {ckpt}", flush=True)
            elif ckpt_model.is_file() and 0 < len(saved["history"]) < epochs:
                model, history, start = keras.models.load_model(str(ckpt_model)), saved["history"], len(saved["history"])
                resumed = f"resumed from epoch {start + 1}"
                print(f"↻ Resuming from epoch {start + 1}/{epochs}: model + Adam state loaded from {ckpt_model} "
                      f"(train shuffle order recomputed from seed {cfg.seed})", flush=True)
        else:
            print(f"⚠ The checkpoint in {ckpt} belongs to another configuration: not resumed, training from scratch", flush=True)
    if start == 0:
        mod.compile_like_paper(model, lr)
    print(f"{n_classes} classes · {int(counts.sum()):,} train images ({', '.join(f'{l} {int(n):,}' for l, n in zip(classes, counts))}) · images "
          f"{cfg.image_size}×{cfg.image_size}×{channels} · paper protocol: Adam lr = {lr:g}, batch {cfg.batch}, {epochs} fixed epochs, "
          f"{mod.LOSS_PAPER}, no class weight, no early stopping, model = after the last epoch · monitored split (learning curves only): "
          f"{monitor_split or 'none'} · {describe_environment()}", flush=True)
    t0 = time.time()
    if start < epochs:
        cbs = ([LogMacroF1(ds_monitor, n_classes)] if ds_monitor is not None else []) \
            + [SaveEveryEpoch(ckpt_model, ckpt_history, history, header), keras.callbacks.TerminateOnNaN()]
        model.fit(ds_train, validation_data=ds_monitor, epochs=epochs, initial_epoch=start, callbacks=cbs, shuffle=False, verbose=2)
        if len(history) < epochs:
            raise RuntimeError(f"Only {len(history)}/{epochs} epochs ran (non-finite loss?): see {ckpt_history}")
        model.save(str(ckpt_done))
        ckpt_model.unlink(missing_ok=True)
    total_seconds = round(sum(r["seconds"] for r in history), 1)
    f1 = [r.get("select_f1") for r in history]
    result = {"protocol": "paper", "select_split": monitor_split, "selected_epoch": epochs, "class_weight": None, "resumed": resumed,
              "phase_1": {"epochs_run": epochs, "best_epoch": epochs, "best_select_f1": f1[-1], "seconds": total_seconds,
                          "note": "paper protocol: the last epoch is used, f1 is that of the last epoch"},
              "phase_2": None, "history": history, "seconds": total_seconds, "seconds_this_session": round(time.time() - t0, 1), "environment": describe_environment()}
    if any(v is not None for v in f1):
        best = max(range(len(f1)), key=lambda i: -1 if f1[i] is None else f1[i])
        print(f"Done {epochs} epochs · {total_seconds / 60:.1f} min (this session {result['seconds_this_session'] / 60:.1f}) · macro-F1 {monitor_split} at the last epoch "
              f"{f1[-1]:.4f} · highest {f1[best]:.4f} at epoch {best + 1} (for information only, NOT used to select the model)", flush=True)
    else:
        print(f"Done {epochs} epochs · {total_seconds / 60:.1f} min", flush=True)
    return model, result


def clear_checkpoint(save_dir):
    """Drops the ⑦ checkpoint of the previous run (<save_dir>/ckpt_training/: model_in_progress / model_training_done / history_in_progress) so that train_like_paper
    trains from scratch. Called when this run has just rebuilt the images in ① → ⑥ (MODE = "full_run"); NOT called for MODE = "resume_training". Returns True if something was deleted."""
    import shutil
    ckpt = pathlib.Path(save_dir) / "ckpt_training"
    if not ckpt.exists() and (pathlib.Path(save_dir) / "ckpt_7_2").exists():   # folder name before the step renumbering of 2026-11-24
        ckpt = pathlib.Path(save_dir) / "ckpt_7_2"
    if not ckpt.exists():
        return False
    names = sorted(p.name for p in ckpt.iterdir())
    shutil.rmtree(ckpt)
    print(f"Deleted the ⑦ checkpoint of the previous run ({ckpt}: {', '.join(names)}): this run rebuilt the images in ① → ⑥, so ⑦ trains from scratch "
          f"(resuming only with MODE = \"resume_training\")", flush=True)
    return True
