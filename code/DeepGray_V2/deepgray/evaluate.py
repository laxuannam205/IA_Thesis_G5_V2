"""Steps ⑧ (val) and ⑨ (test), shared by every Keras CNN: class probabilities from an image table, metrics, reloading a saved model."""
import pathlib

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .image_loader import decode
from .compat import keras


def predict(model, table, results_dir, batch=16, image_size=512, channels=3):
    """Probability of every class for every image of table (row order preserved), reading the PNGs of the image_path column (relative to
    results_dir) with the very decoder of image_loader. Array n × n_classes."""
    root = pathlib.Path(results_dir)
    if not len(table):
        return np.zeros((0, model.output_shape[-1]))
    paths = [str(root / p) for p in table.image_path]
    size = (image_size, image_size)
    ds = (tf.data.Dataset.from_tensor_slices(paths)
          .map(lambda p: decode(p, size, channels), num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch).prefetch(tf.data.AUTOTUNE))
    return np.asarray(model.predict(ds, verbose=0), dtype=np.float32)


def evaluate(table, probs, classes, split_name):
    """Accuracy, per-class and macro-averaged precision / recall / F1, confusion matrix.
    Returns a dict: metrics (overall numbers), prediction (predicted class indices), per_class (DataFrame), cm (confusion matrix)."""
    y = table.label.map({l: n for n, l in enumerate(classes)}).to_numpy()
    d = probs.argmax(1)
    p, r, f1, support = precision_recall_fscore_support(y, d, labels=range(len(classes)), zero_division=0)
    cm = confusion_matrix(y, d, labels=range(len(classes)))
    metrics = {"split": split_name, "n_images": int(len(y)), "accuracy": float((y == d).mean()) if len(y) else float("nan"),
               "precision_macro": float(p.mean()), "recall_macro": float(r.mean()), "f1_macro": float(f1.mean())}
    print(headline(metrics, len(classes)))
    per_class = pd.DataFrame({"precision": p, "recall": r, "F1": f1, "n_images": support}, index=classes).round(3)
    return {"metrics": metrics, "prediction": d, "per_class": per_class, "cm": cm}


def headline(metrics, n_classes):
    """One line with the results of a split (the line evaluate() prints)."""
    return (f"Split {metrics['split']}: {metrics['n_images']} images · accuracy = {metrics['accuracy']:.2%} · precision = {metrics['precision_macro']:.2%} · "
            f"recall = {metrics['recall_macro']:.2%} · F1 = {metrics['f1_macro']:.2%} (macro average over {n_classes} families)")


def load_model(path, custom_objects=None):
    """Reloads a saved model.keras (to keep predicting without retraining). custom_objects: custom layers of the CNN (if any).
    cnn_capsule.model is imported first (when the package sits next to deepgray/) so that its CapsuleLayer is registered with Keras; a model without
    that layer loads the same way."""
    import importlib
    try:
        importlib.import_module("cnn_capsule.model")
    except ImportError:
        pass
    return keras.models.load_model(str(path), custom_objects=custom_objects)
