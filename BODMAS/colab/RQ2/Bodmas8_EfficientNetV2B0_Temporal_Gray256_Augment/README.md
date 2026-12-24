# Bodmas8_EfficientNetV2B0_Temporal_Gray256_Augment

BODMAS-8 (8 classes), the group's temporal split, CNN EfficientNetV2-B0, on the image set `bodmas_gray256.zip` (grayscale images of 256 × 256). The notebook shows the 9 steps of the
pipeline: a step whose result already exists is recognised and read, the others run on Colab with the group's script `train.py`.

## Run

Open `Bodmas8_EfficientNetV2B0_Temporal_Gray256_Augment.ipynb` in Colab, pick a GPU runtime, **Runtime → Run all**. Nothing to edit.

## The 9 steps

| Step | In this notebook |
|:-:|---|
| ① Input data | already done · read from `bodmas_gray256.zip` (`grayscale_log.csv`) |
| ② De-duplication | already done · the zip holds the files it kept |
| ③ Image | already done · sizes read from the log of the zip |
| ④ Fixed size: every image resized to one size | already done · read from `bodmas_gray256.zip` |
| ⑤ Split | already done · read from `master_dataset_manifest_temporal.csv` (the group's temporal split inside each class: malware by the time of the BODMAS metadata, oldest → train, newest → test; benign at random; 5,661 / 1,888 / 1,885) |
| ⑥ Class balancing by augmentation | **runs here** (`train.py`) |
| ⑦ Train EfficientNetV2-B0 | runs here: one call of `train.py` |
| ⑧ Validation | runs here: the val predictions of the run, scored |
| ⑨ Test | runs here: the test predictions of the run, scored |

The image set `bodmas_gray256.zip` and the split files are in the group's Drive folder `bodmas`; the notebook reads them from there. A copy of a file on your Drive (the group's folder `bodmas`, through its shortcut in My Drive)
is used when there is one; otherwise the file is downloaded. A run whose results folder is already on Drive is not trained again: the notebook shows it.

Results: tables Accuracy | Score (Macro, Weighted) | Precision | Recall | F1 Score and the figures (⑧ short: table + two small figures; ⑨ in full, per class).
The main result is the macro-F1. The last cell compares the run with every other finished run in `BODMAS/colab/` (all research-question folders; paired test on the same test images).

## Folder

| Item | Content |
|---|---|
| `Bodmas8_EfficientNetV2B0_Temporal_Gray256_Augment.ipynb` | the notebook |
| `results_Bodmas8_EfficientNetV2B0_Temporal_Gray256_Augment_seed<SEED>/` | written by `train.py`: `metrics.json`, `config.json`, `image_list.csv`, `history.csv`, predictions, `report.txt`, `best.keras`, figures, `train_log.txt` |

The script is not in this folder: the notebook calls `IA_Thesis_G5_V2/code/train.py`, the one copy shared by the runs.

## Switches (cell 0.1)

- `SEED = 1`: the training seed of `train.py` (`--seed`); the split is the one temporal file whatever the seed; every seed has its own results folder.
- `TRIAL = True`: quick check of the whole notebook (1 + 1 epochs, at most 300 images per part).
- `RERUN = True`: train again although the results are on Drive.
- `OPTIONS = ["--batch-size", "8"]`: more options for `train.py`.
