# -*- coding: utf-8 -*-
"""Compatibility layer between TF 2.15 (tf.keras = Keras 2) and Keras 3 (TF >= 2.16).

The whole package gets Keras through `tf.keras` so that it always uses the Keras version bundled with
TensorFlow. Every place where the two versions differ in API is gathered in this file.
"""
import numpy as np
import tensorflow as tf

keras = tf.keras
L = keras.layers


def _get_keras_version():
    """Return the version string of the Keras in use (for example "2.15.0" or "3.6.0")."""
    v = getattr(keras, "__version__", None)
    if v is None:
        try:
            import keras as _k  # standalone Keras 3
            v = _k.__version__
        except Exception:
            v = "0"
    return str(v)


KERAS_VERSION = _get_keras_version()
IS_KERAS3 = int(KERAS_VERSION.split(".")[0]) >= 3


def set_global_seed(seed=42):
    """Fix the seed of Python, NumPy and the backend (equivalent to keras.utils.set_random_seed)."""
    keras.utils.set_random_seed(seed)


def ensure_channels_last():
    """Raise a clear error if Keras is set to channels_first (the backbone only supports channels_last)."""
    fmt = keras.backend.image_data_format()
    if fmt != "channels_last":
        raise RuntimeError(
            f"The backbone only supports image_data_format='channels_last', currently it is '{fmt}'. "
            "Call keras.backend.set_image_data_format('channels_last')."
        )


def set_mixed_precision(enabled):
    """Turn global mixed precision on (True) or off (False).

    Args:
        enabled: True -> policy "mixed_float16"; False -> policy "float32".
    """
    keras.mixed_precision.set_global_policy("mixed_float16" if enabled else "float32")


def current_policy_name():
    """Name of the current global dtype policy (for example "float32" or "mixed_float16")."""
    return keras.mixed_precision.global_policy().name


def num_elements(w):
    """Number of elements of a weight variable (whether the shape type is TF2.15's or Keras 3's)."""
    return int(np.prod([int(d) for d in w.shape]))


def count_params_split(model):
    """Count the parameters of `model`.

    Returns:
        (trainable, non_trainable): two integers. Computed from the current `trainable` flag of
        each layer, so it correctly reflects the state after `set_trainable`.
    """
    trainable = sum(num_elements(w) for w in model.trainable_weights)
    non_trainable = sum(num_elements(w) for w in model.non_trainable_weights)
    return trainable, non_trainable
