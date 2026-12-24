# Bodmas8_EfficientNetV2B0_Random_GrayResized_NoAugment

BODMAS-8 (8 classes), the group's random split, CNN EfficientNetV2-B0, on the image set `bodmas_gray.zip` (grayscale images at their own size, brought to one size here). The notebook shows the 9 steps of the
pipeline: a step whose result already exists is recognised and read, the others run on Colab with the group's script `train.py`. **Step ⑥ (class balancing by augmentation) is off in this run** (`AUGMENT = False`); the other runs on the group's image sets keep it.

## Run

Open `Bodmas8_EfficientNetV2B0_Random_GrayResized_NoAugment.ipynb` in Colab, pick a GPU runtime, **Runtime → Run all**. Nothing to edit.

## The 9 steps

| Step | In this notebook |
|:-:|---|
| ① Input data | already done · read from `bodmas_gray.zip` (`grayscale_log.csv`) |
| ② De-duplication | already done · the zip holds the files it kept |
| ③ Image | already done · sizes read from the log of the zip |
| ④ Fixed size: every image resized to one size | not in this zip → **runs here** (`IMAGE_SIZE`, cell 0.1) |
| ⑤ Split | already done · read from `master_dataset_manifest_seed<SEED>.csv` (the group's random split with that seed, inside each class, 5,661 / 1,887 / 1,886) |
| ⑥ Class balancing by augmentation | **off in this run** (`AUGMENT = False`, cell 0.1 → `train.py --aug-balance 0`): the train part keeps its 5,661 images |
| ⑦ Train EfficientNetV2-B0 | runs here: one call of `train.py` |
| ⑧ Validation | runs here: the val predictions of the run, scored |
| ⑨ Test | runs here: the test predictions of the run, scored |

The image set `bodmas_gray.zip` and the split files are in the group's Drive folder `bodmas`; the notebook reads them from there. A copy of a file on your Drive (the group's folder `bodmas`, through its shortcut in My Drive)
is used when there is one; otherwise the file is downloaded. A run whose results folder is already on Drive is not trained again: the notebook shows it.

Results: tables Accuracy | Score (Macro, Weighted) | Precision | Recall | F1 Score and the figures (⑧ short: table + two small figures; ⑨ in full, per class).
The main result is the macro-F1. The last cell compares the run with every other finished run in `BODMAS/colab/` (all research-question folders; paired test on the same test images).

## Folder

| Item | Content |
|---|---|
| `Bodmas8_EfficientNetV2B0_Random_GrayResized_NoAugment.ipynb` | the notebook |
| `results_Bodmas8_EfficientNetV2B0_Random_GrayResized_NoAugment_<IMAGE_SIZE>px_seed<SEED>/` | written by `train.py`: `metrics.json`, `config.json`, `image_list.csv`, `history.csv`, predictions, `report.txt`, `best.keras`, figures, `train_log.txt` |

The script is not in this folder: the notebook calls `IA_Thesis_G5_V2/code/train.py`, the one copy shared by the runs.

## Switches (cell 0.1)

- `SEED = 1`: 1, 2 or 3 = the group's split file `master_dataset_manifest_seed<SEED>.csv` and the training seed of `train.py`; every seed has its own results folder.
- `IMAGE_SIZE = 224`: side of the images given to the CNN (224 = default input of keras EfficientNetV2B0; 256 and 512 repeat the runs on `bodmas_gray256.zip` and `bodmas_gray512.zip`); every size has its own results folder.
- `AUGMENT = False`: step ⑥ off (`train.py --aug-balance 0`). `True` = the default of `train.py`, as in the other runs; its results go to a folder ending in `_augment_seed<SEED>`.
- `TRIAL = True`: quick check of the whole notebook (1 + 1 epochs, at most 300 images per part).
- `RERUN = True`: train again although the results are on Drive.
- `OPTIONS = ["--batch-size", "8"]`: more options for `train.py`.
