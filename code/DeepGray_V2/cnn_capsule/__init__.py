"""cnn_capsule: the CNN of step ⑦ in v8 compact = the CNN + Capsule of Saxena & Das (2026; Zenodo DOI 10.5281/zenodo.18617994, "Model 2" of the manuscript
*Hierarchical Malware Detection, Family Identification, and Variant Attribution Using CNN-Based Hybrid Models on Grayscale Executable Images*),
trained from scratch with the exact protocol of the paper (section 4.6). This package replaces effv2b0/ of v6 compact; deepgray/ (① → ⑥, image_loader, evaluate, compat) is shared.

    model        build_model, count_params_analytic (formula), expected_shapes, check_architecture, print_shape_table, compile_like_paper (Adam 1e-4,
                 categorical_crossentropy), describe; CapsuleLayer (custom layer, registered as 'deepgray>CapsuleLayer'), check_capsule, tf32_info
    train        train_like_paper: 50 fixed epochs, batch 32, no intervening callback, model = after the last epoch; LogMacroF1 (learning curves only),
                 SaveEveryEpoch (checkpoint after every epoch in ckpt_training/ to resume when Colab disconnects)

Modules are loaded only when used (cnn_capsule.model, cnn_capsule.train): importing this package needs no TensorFlow (count_params_analytic, expected_shapes work on a machine without TF).
"""
import importlib

__all__ = ["model", "train"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'cnn_capsule' has no attribute '{name}'")
