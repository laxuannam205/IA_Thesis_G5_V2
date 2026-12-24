# -*- coding: utf-8 -*-
"""Keras compatibility layer shared by every CNN of step ⑦: TF 2.15 (tf.keras = Keras 2) and Keras 3 (TF >= 2.16).

All the code takes Keras through `tf.keras`, so it always uses the Keras bundled with the installed TensorFlow. Every place where the two
APIs differ is gathered in this file, plus a few functions describing the machine (GPU, versions) for the results.
"""
import numpy as np
import tensorflow as tf

keras = tf.keras
L = keras.layers


def _keras_version():
    """Version string of the Keras in use (e.g. "2.15.0" or "3.6.0")."""
    v = getattr(keras, "__version__", None)
    if v is None:
        try:
            import keras as _k  # standalone Keras 3
            v = _k.__version__
        except Exception:
            v = "0"
    return str(v)


KERAS_VERSION = _keras_version()
IS_KERAS3 = int(KERAS_VERSION.split(".")[0]) >= 3


def set_global_seed(seed=42):
    """Fixes the Python, NumPy and backend seeds (equivalent to keras.utils.set_random_seed)."""
    keras.utils.set_random_seed(seed)


def ensure_channels_last():
    """Raises a clear error if Keras is set to channels_first (the backbone only supports channels_last)."""
    fmt = keras.backend.image_data_format()
    if fmt != "channels_last":
        raise RuntimeError(
            f"The backbone only supports image_data_format='channels_last', currently '{fmt}'. "
            "Call keras.backend.set_image_data_format('channels_last')."
        )


def set_mixed_precision(enabled):
    """Turns global mixed precision on (True) or off (False).

    Args:
        enabled: True -> policy "mixed_float16"; False -> policy "float32".
    """
    keras.mixed_precision.set_global_policy("mixed_float16" if enabled else "float32")


def current_policy_name():
    """Name of the current global dtype policy (e.g. "float32" or "mixed_float16")."""
    return keras.mixed_precision.global_policy().name


def n_elements(w):
    """Number of elements of a weight variable (whatever the shape type of TF 2.15 or Keras 3)."""
    return int(np.prod([int(d) for d in w.shape]))


def count_params_split(model):
    """Counts the parameters of `model`.

    Returns:
        (trainable, non_trainable): two integers. Computed from the current `trainable` flag of every layer,
        so they reflect the result of `set_trainable`.
    """
    trainable = sum(n_elements(w) for w in model.trainable_weights)
    non_trainable = sum(n_elements(w) for w in model.non_trainable_weights)
    return trainable, non_trainable


def describe_device():
    """Name of the available GPU (or a CPU warning)."""
    gpu = tf.config.list_physical_devices("GPU")
    names = []
    for g in gpu:
        try:
            names.append(tf.config.experimental.get_device_details(g).get("device_name", g.name))
        except Exception:
            names.append(g.name)
    return ", ".join(names) if names else "CPU (NO GPU: training will be very slow)"


def describe_environment():
    return f"TensorFlow {tf.__version__} · Keras {KERAS_VERSION} ({'Keras 3' if IS_KERAS3 else 'Keras 2'}) · {describe_device()}"
