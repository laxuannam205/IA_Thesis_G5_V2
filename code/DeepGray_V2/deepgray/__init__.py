"""deepgray: the 9-step DeepGray pipeline, from raw PE files to grayscale images for a CNN and the evaluation metrics.

Importing the package loads nothing heavy (a module is loaded only when first used: dg.dedup.deduplicate(...)), so a machine without
TensorFlow can still run ① → ⑥ (build the grayscale images); ⑦ → ⑨ need TensorFlow (Colab GPU).

    ① data           file list, labels (folder names), first-seen timestamps, dropping files listed in a CSV
    ② dedup          de-duplication on the raw binaries: SHA-256 → MinHash + LSH → Jaccard on byte 16-grams ≥ τ → filtering (union-find)
    ② dedup_memory   decision memory: the pairs of a full ② run are saved and reused by a later run of exactly the same input (files by SHA-256, parameters, code)
    ③ grayscale      1 byte = 1 pixel, width W from the Nataraj (2011) table
    ④ pca            PCA keeping 95 % of the variance, then resize to 512 × 512 (ImageStore: an image is built only when needed)
    ③ ④ image_cache  image memory table: the 512 × 512 image of a file is saved the first time it is built and reused by later runs (key: SHA-256 of the content)
    ⑤ split          60 / 20 / 20 inside each family by time (families without timestamps: seeded random), or at random for every family (Config.split_method = "random")
    ⑥ balance        balancing BY AUGMENTATION, train split only — the rule: no undersampling, the families with < 1,000 files (after ②) are flagged …
    ⑥ augment        … and each of their train images yields the 7 remaining symmetries of the square (group D4); the PNGs are then saved (end of stage 1)
    save_results     evidence of step ②; grayscale PNGs + image_list.csv (output of ① → ⑥); model, results.json, DONE.json (after ⑨)
    image_set        identity card of an image set (images_manifest.json): what the images were built from + a fingerprint of the images; checked before ⑦ runs on existing images

    Shared by every CNN in ⑦ → ⑨ (the CNN itself lives in its own package next to deepgray/, here effv2b0/):
    image_loader     reads the images/<split>/<family>/*.png tree into an image table and a tf.data.Dataset; copies images to the Colab disk
    evaluate         ⑧ ⑨: predictions from an image table; accuracy, per-family and macro precision / recall / F1, confusion matrix; model reload
    compat           Keras 2 / Keras 3, seed, mixed precision, GPU and environment description

    config           every parameter of the 9 steps in one dataclass (shared by the notebook, build_gray_images.py and run_pipeline.py)
    pipeline         main machine: ① → ④ into a grayscale image set · Colab: ⑤ → ⑨ from that set (no notebook needed)

    V2 (2026-12-09): one code folder and one notebook for the 8 runs of the thesis
    runs             the 8 run names → dataset, classes, split method, classifier (the notebook sets RUN = "<name>")
    gray_input       grayscale image set: written by the main machine after ④, read on Colab as the input of the notebook (no PE file on Colab)
    classifier       step ⑦: EfficientNetV2-B0 (effv2b0/), CNN–BiLSTM (cnn_bilstm/) or CNN–Capsule (cnn_capsule/), picked by Config.model
    plots            figures   ·   record: the notebook records / replays the outputs of the ① → ⑥ cells
"""
import importlib

__version__ = "6.0"     # algorithm = version 6: ② τ = 0.7 · ⑥ no undersampling, D4 (7 images per original, no T3) · ⑦ effv2b0 two-phase training
__variant__ = "V2 gray-image input"     # 2026-12-09: copy of the "6 compact perfile" build (DeepGray_EfficientNetV2B0) + the cnn_bilstm / cnn_capsule packages of the
#   v7 / v8 builds; ① → ④ run on the main machine (build_gray_images.py), Colab reads the grayscale images and runs ⑤ → ⑨; one RUN name picks one of the 8 runs
#   2026-11-22 "6 compact random": BODMAS-5 with a seeded random split (seed 42) — the ⚙️ cell sets timestamp_file = None; algorithm and deepgray/ code unchanged from v6 compact
#   2026-11-23: code, notebook and documents translated to English (identifiers, file and column names included); logic unchanged, checked token by token
#   2026-12-05: image memory table of ③ ④ (image_cache.py, Config.image_cache_dir): a file whose image was built by an earlier run skips ③ ④ and reuses it; pixels unchanged
#   2026-12-05: decision memory of ② (dedup_memory.py, Config.dedup_memory_dir): same input files, parameters and dedup.py → the saved pairs are reused, Step 3 is run again on them
#   2026-12-05 (after the Colab runs of 2026-12-04): reading one small file from Drive costs about 0.6 s, so on Colab the image memory table works on the local disk and
#   Drive holds PACK files (image_cache.py, Config.image_cache_local); ⑥ writes the images to the local disk and the results folder gets ONE images.zip
#   (Config.images_local_dir); the ② memory has its own folder, can take a raw-data fingerprint instead of re-reading every file, and keeps the ② cache on Drive
#   2026-12-05: identity card of the image set (image_set.py, images_manifest.json written by ⑥) and notebook MODE = "reuse_images": ⑦ → ⑨ on the images of an earlier
#   full run after the card was checked against the folder and the configuration of ① → ⑥; algorithm unchanged
#   2026-12-05: Config.split_method ("temporal" | "random") merged in from the random8 build (split.py is that build's file; "temporal" = the code of this build),
#   and the notebook can use ONE shared code folder (CODE_PATH in cell 0.1) for every project folder
#   2026-12-10: second output of step ④ (Config.pca_output = "projection": the PCA projection itself is the image; pca.py OUTPUTS) for the control run
#   Bodmas_8_Temporal_PCA; the 8 thesis runs and their image sets are unchanged ("reconstruct"). A set built from this date on is one folder of the single zip
#   dataset/anhxam.zip (gray_input.write_set(shared_zip=...), fetch(zip, dest, member)), the one input file of the notebook
__all__ = ["data", "dedup", "dedup_memory", "grayscale", "pca", "image_cache", "balance", "split", "augment", "save_results", "image_set",
           "image_loader", "evaluate", "compat", "config", "pipeline", "plots", "record", "runs", "gray_input", "classifier", "Config"]


def __getattr__(name):
    if name == "Config":
        return importlib.import_module(".config", __name__).Config
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'deepgray' has no attribute '{name}'")
__steps__ = "2026-11-24"  # step numbering: ⑤ split · ⑥ balancing by augmentation (rule + 7 symmetries + PNGs, train only) · ⑦ train the CNN (README section 0.6)
