"""Step ⑦ · the classifier named by Config.model, behind one interface (V2, 2026-12-09). The three packages sit next to deepgray/:

    effv2b0       EfficientNetV2-B0, ImageNet weights, two-phase fine-tuning (effv2b0/train.py), 3 channels
    cnn_bilstm    CNN–BiLSTM of Saxena & Das (2026), paper protocol (cnn_bilstm/train.py: train_like_paper), 1 channel
    cnn_capsule   CNN–Capsule of Saxena & Das (2026), paper protocol (cnn_capsule/train.py: train_like_paper), 1 channel

    package(cfg)                       the package of cfg.model
    check(cfg, n_classes)              quick checks of the architecture before spending GPU time
    build(cfg, n_classes)              (model, backbone or None)
    summary(cfg, model, backbone)      prints the structure
    train(cfg, model, backbone, image_dir, classes, fresh)   (model, result dict)
"""
import importlib

from .runs import MODELS


def package(cfg):
    if cfg.model not in MODELS:
        raise ValueError(f"Config.model must be one of {list(MODELS)}, got {cfg.model!r}")
    return importlib.import_module(MODELS[cfg.model]["package"])


def title(cfg):
    return MODELS[cfg.model]["title"]


def is_paper(cfg):
    """True for the two classifiers trained with the paper protocol (fixed epochs, no early stopping, model = after the last epoch)."""
    return cfg.train_protocol == "paper"


def _validate(cfg):
    expected = MODELS[cfg.model]["config"]
    wrong = {k: (getattr(cfg, k), v) for k, v in expected.items() if k in ("train_protocol", "image_channels") and getattr(cfg, k) != v}
    if wrong:
        raise ValueError(f"Config does not match the classifier {cfg.model}: " + ", ".join(f"{k} = {a!r} (expected {b!r})" for k, (a, b) in wrong.items()))


def check(cfg, n_classes):
    """Checks of the package before training (parameter counts against the formula / the reference, layer shapes). Raises AssertionError on failure."""
    _validate(cfg)
    pkg = package(cfg)
    if cfg.model == "effv2b0":
        results = pkg.run_all_checks(only=[1, 2, 3])
        assert all(results.values()), "A check of effv2b0 FAILED: see the messages above"
        return results
    return pkg.model.check_architecture(n_classes, cfg.image_size, cfg.image_channels)


def build(cfg, n_classes):
    """Builds the classifier with n_classes outputs. Returns (model, backbone); backbone is None for the two paper-protocol classifiers."""
    _validate(cfg)
    pkg = package(cfg)
    if cfg.model == "effv2b0":
        return pkg.train.build_model(n_classes, cfg.weights, cfg.image_size, cfg.dropout)
    return pkg.model.build_model(n_classes, cfg.image_size, cfg.image_channels), None


def summary(cfg, model, backbone=None):
    pkg = package(cfg)
    if cfg.model == "effv2b0":
        pkg.train.summary(backbone)
    else:
        pkg.model.print_shape_table(model)
        print(pkg.model.describe())
        print(f"parameters: {model.count_params():,} (formula: {pkg.model.count_params_analytic(model.output_shape[-1], cfg.image_size, cfg.image_channels):,})")


def train(cfg, model, backbone, image_dir, classes, fresh=True):
    """Trains the classifier on <image_dir>/images/train/ and returns (model, result).
    two_phase: effv2b0.train.train. paper: train_like_paper with a checkpoint after every epoch in <cfg.results_dir>/ckpt_training/; fresh = True drops the
    checkpoint of an earlier run first (train from scratch), False resumes from the last saved epoch (after a Colab disconnection)."""
    _validate(cfg)
    pkg = package(cfg)
    if cfg.model == "effv2b0":
        return model, pkg.train.train(model, backbone, image_dir, classes, cfg)
    if fresh:
        pkg.train.clear_checkpoint(cfg.results_dir)
    return pkg.train.train_like_paper(model, image_dir, classes, cfg, save_dir=cfg.results_dir)
