"""The 8 runs of the thesis + 1 control run behind ONE name (V2, 2026-12-09): the notebook sets RUN = "<name>" and everything else follows from this table.

    name                          dataset     classes  split      classifier (step ⑦)   image of step ④
    Bodmas_8_Temporal             BODMAS-8    8        temporal   EfficientNetV2-B0     reconstruct
    Bodmas_8_Random               BODMAS-8    8        random     EfficientNetV2-B0     reconstruct
    Bodmas_5_EfficientNetV2_B0    BODMAS-5    5        random     EfficientNetV2-B0     reconstruct
    Bodmas_5_CNN_BiLSTM           BODMAS-5    5        random     CNN–BiLSTM            reconstruct
    Bodmas_5_CNN_Capsule          BODMAS-5    5        random     CNN–Capsule           reconstruct
    Rawmal_EfficientNetV2_B0      RawMal-TF   5        random     EfficientNetV2-B0     reconstruct
    Rawmal_CNN_BiLSTM             RawMal-TF   5        random     CNN–BiLSTM            reconstruct
    Rawmal_CNN_Capsule            RawMal-TF   5        random     CNN–Capsule           reconstruct
    Bodmas_8_Temporal_PCA         BODMAS-8    8        temporal   EfficientNetV2-B0     projection      (control run, 2026-12-10)

Three tables: IMAGE_SETS (the grayscale image sets built on the main machine by build_gray_images.py: steps ① → ④), MODELS (the three classifiers of step ⑦)
and RUNS (image set + classes + split method + classifier). BODMAS-5 has no image set of its own: it is the 5 classes of the BODMAS-8 set that RawMal-TF also has
(the files that passed ② in the 8-class run), so the three BODMAS-5 runs read the BODMAS-8 images and keep those 5 classes.

Bodmas_8_Temporal_PCA = Bodmas_8_Temporal with one change: the image written by step ④ is the PCA projection itself (deepgray/pca.py, OUTPUTS["projection"])
in place of the image projected and rebuilt. Same files, same ② result, same split, same classifier.

Where the notebook reads the images (describe(): image_input, image_member): the two sets of 2026-12-09 have a zip of their own (<folder>/gray_images.zip);
a set built from 2026-12-10 on is one folder of the single zip dataset/anhxam.zip (IMAGE_SETS: "zip" + the set name as the folder inside it).
"""
import pathlib
import re

FIVE = ["backdoor", "downloader", "dropper", "virus", "worm"]
EIGHT = ["backdoor", "benign", "downloader", "dropper", "ransomware", "trojan", "virus", "worm"]

# ------------------------------------------------------------------------------------------------------------------------------------
# Grayscale image sets (output of ① → ④ on the main machine). `folder` is relative to the Drive root; `build` = the Config values of ① ②.
# keep_list = the files that passed ② in the thesis run (image_sets/*.csv, with their ② results): ② is not repeated for them.
# ------------------------------------------------------------------------------------------------------------------------------------
SHARED_ZIP = "dataset/anhxam.zip"            # the one input file of the notebook for every set built from 2026-12-10 on (relative to the Drive root)
IMAGE_SETS = {
    "bodmas8": {
        "title": "BODMAS-8", "folder": "BODMAS/dataset/Dataset_Bodmas_8", "classes": EIGHT,
        "input_files": 17890,                # ① files of the thesis run (the row count of its step ② results)
        "build": {"keep_list": "image_sets/kept_files_bodmas8.csv", "pe_filter": False, "mixed_label": "keep", "dedup_method": "union_find"},
        "dedup_rule": "connected groups (union-find), one representative per group (earliest first seen); a group holding more than one label is kept and flagged",
    },
    "rawmal": {
        "title": "RawMal-TF", "folder": "RawMalTF/dataset/Dataset_Rawmal", "classes": FIVE,
        "input_files": 20163,
        "build": {"keep_list": "image_sets/kept_files_rawmal.csv", "pe_filter": False, "mixed_label": "drop", "dedup_method": "union_find"},
        "dedup_rule": "connected groups (union-find), one representative per group (smallest SHA-256: no timestamps); a group holding more than one label is removed whole",
    },
    # 2026-12-10 · the files of "bodmas8" (same kept list), step ④ writes the projection. Sets from this date on live in ONE zip: SHARED_ZIP/<set name>/.
    "bodmas8_pca": {
        "title": "BODMAS-8 · PCA projection", "zip": SHARED_ZIP, "classes": EIGHT,
        "input_files": 17890,
        "build": {"keep_list": "image_sets/kept_files_bodmas8.csv", "pe_filter": False, "mixed_label": "keep", "dedup_method": "union_find", "pca_output": "projection"},
        "dedup_rule": "connected groups (union-find), one representative per group (earliest first seen); a group holding more than one label is kept and flagged",
    },
}


def image_input(image_set):
    """(path of the zip the notebook reads, relative to the Drive root; folder of the set inside that zip or None when the zip holds that set only)."""
    info = IMAGE_SETS[image_set]
    return (info["zip"], image_set) if "zip" in info else (f"{info['folder']}/gray_images.zip", None)

# ------------------------------------------------------------------------------------------------------------------------------------
# Classifiers of step ⑦: `config` = the Config values that differ from the defaults; `package` = folder next to deepgray/.
# ------------------------------------------------------------------------------------------------------------------------------------
MODELS = {
    "effv2b0": {
        "title": "EfficientNetV2-B0", "package": "effv2b0",
        "summary": "ImageNet weights, two-phase fine-tuning (head only, then from block6a), early stopping on the val macro-F1, class weight, label smoothing",
        "config": {"model": "effv2b0", "train_protocol": "two_phase", "image_channels": 3, "batch": 16},
    },
    "cnn_bilstm": {
        "title": "CNN–BiLSTM", "package": "cnn_bilstm",
        "summary": "Saxena & Das (2026), trained from scratch with the paper protocol: Adam 1e-4, batch 32, 50 fixed epochs, model = after the last epoch",
        "config": {"model": "cnn_bilstm", "train_protocol": "paper", "image_channels": 1, "batch": 32, "epochs_paper": 50, "lr_paper": 1e-4},
    },
    "cnn_capsule": {
        "title": "CNN–Capsule", "package": "cnn_capsule",
        "summary": "Saxena & Das (2026), trained from scratch with the paper protocol: Adam 1e-4, batch 32, 50 fixed epochs, model = after the last epoch",
        "config": {"model": "cnn_capsule", "train_protocol": "paper", "image_channels": 1, "batch": 32, "epochs_paper": 50, "lr_paper": 1e-4},
    },
}

# ------------------------------------------------------------------------------------------------------------------------------------
# The 8 runs of the thesis, then the control runs. The run folder on Drive (notebook + results) = <branch>/colab/<name>, relative to the Drive root.
# ------------------------------------------------------------------------------------------------------------------------------------
RUNS = {
    "Bodmas_8_Temporal":          {"dataset": "BODMAS-8",  "image_set": "bodmas8", "classes": EIGHT, "split": "temporal", "model": "effv2b0",     "branch": "BODMAS"},
    "Bodmas_8_Random":            {"dataset": "BODMAS-8",  "image_set": "bodmas8", "classes": EIGHT, "split": "random",   "model": "effv2b0",     "branch": "BODMAS"},
    "Bodmas_5_EfficientNetV2_B0": {"dataset": "BODMAS-5",  "image_set": "bodmas8", "classes": FIVE,  "split": "random",   "model": "effv2b0",     "branch": "BODMAS"},
    "Bodmas_5_CNN_BiLSTM":        {"dataset": "BODMAS-5",  "image_set": "bodmas8", "classes": FIVE,  "split": "random",   "model": "cnn_bilstm",  "branch": "BODMAS"},
    "Bodmas_5_CNN_Capsule":       {"dataset": "BODMAS-5",  "image_set": "bodmas8", "classes": FIVE,  "split": "random",   "model": "cnn_capsule", "branch": "BODMAS"},
    "Rawmal_EfficientNetV2_B0":   {"dataset": "RawMal-TF", "image_set": "rawmal",  "classes": FIVE,  "split": "random",   "model": "effv2b0",     "branch": "RawMalTF"},
    "Rawmal_CNN_BiLSTM":          {"dataset": "RawMal-TF", "image_set": "rawmal",  "classes": FIVE,  "split": "random",   "model": "cnn_bilstm",  "branch": "RawMalTF"},
    "Rawmal_CNN_Capsule":         {"dataset": "RawMal-TF", "image_set": "rawmal",  "classes": FIVE,  "split": "random",   "model": "cnn_capsule", "branch": "RawMalTF"},
    "Bodmas_8_Temporal_PCA":      {"dataset": "BODMAS-8",  "image_set": "bodmas8_pca", "classes": EIGHT, "split": "temporal", "model": "effv2b0", "branch": "BODMAS"},
}
NAMES = list(RUNS)


def _key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve(name):
    """The exact run name for `name`, compared without case, spaces, '-' and '_' (bodmas_5_efficientnetv2_b0 = Bodmas-5 EfficientNetV2B0)."""
    keys = {_key(n): n for n in NAMES}
    k = _key(name)
    if k in keys:
        return keys[k]
    raise ValueError(f"Unknown run {name!r}. RUN must be one of:\n  " + "\n  ".join(NAMES))


def describe(name):
    """Everything the notebook needs about one run: a dict with name, dataset, image_set (name), image_set_info, classes, split, model, model_info,
    run_folder, results_folder, image_input (the zip the images are read from), image_member (folder of the set inside that zip, None = the zip holds that
    set only), image_folder (folder of that zip). Paths are relative to the Drive root."""
    name = resolve(name)
    r = RUNS[name]
    run_folder = f"{r['branch']}/colab/{name}"
    zip_file, member = image_input(r["image_set"])
    return {"name": name, **r, "image_set_info": IMAGE_SETS[r["image_set"]], "model_info": MODELS[r["model"]],
            "run_folder": run_folder, "results_folder": f"{run_folder}/results_{name}", "image_folder": zip_file.rsplit("/", 1)[0],
            "image_input": zip_file, "image_member": member}


def config(name, results_dir=None, gray_images_dir=None, **override):
    """The Config of one run: defaults + split method + the classifier's values + the output of step ④ of its image set + `override`
    (e.g. batch=8, epochs_paper=2 for a trial)."""
    from .config import Config
    r = describe(name)
    values = {"classes": list(r["classes"]), "split_method": r["split"], "results_dir": results_dir, "gray_images_dir": gray_images_dir,
              **{k: v for k, v in r["image_set_info"]["build"].items() if k == "pca_output"}, **r["model_info"]["config"], **override}
    return Config(**values)


def build_config(image_set, data_dir, code_dir, results_dir=None, rerun_dedup=False, timestamp_file=None, **override):
    """The Config of ① → ④ for one image set (main machine). rerun_dedup = False: keep exactly the files of the kept list of the thesis run (② not repeated);
    True: step ② runs in full on data_dir with the rule of that set."""
    from .config import Config
    info = IMAGE_SETS[image_set]
    build = dict(info["build"])
    keep = build.pop("keep_list")
    values = {"data_dir": data_dir if isinstance(data_dir, (list, tuple)) else str(data_dir), "classes": list(info["classes"]), "timestamp_file": timestamp_file, "results_dir": results_dir,
              "keep_list": None if rerun_dedup else str(pathlib.Path(code_dir) / keep), **build, **override}
    return Config(**values)


def table():
    """The runs as rows (for the notebook overview)."""
    return [{"RUN": n, "dataset": r["dataset"], "classes": len(r["classes"]), "split": r["split"], "classifier (⑦)": MODELS[r["model"]]["title"],
             "image (④)": IMAGE_SETS[r["image_set"]]["build"].get("pca_output", "reconstruct")} for n, r in RUNS.items()]
