# IA_Thesis_G5_V2 · DeepGray, one notebook for the 8 runs

> **About this repository.** It mirrors the Google Drive folder `IA_Thesis_G5_V2` as of 2026-12-24: the code, the notebooks and the recorded results of every run
> (`config.json`, `metrics.json`, `report.txt`, `history.csv`, `predictions_*.csv`, `image_list.csv`, `train_log.txt`, charts).
> The trained checkpoints `best.keras` (41 files, 4.5 GB) are not in the file tree: they are attached to the release
> [`checkpoints`](https://github.com/laxuannam205/IA_Thesis_G5_V2/releases/tag/checkpoints), one file per run and seed, named after its results folder.
> The image sets named under *Layout* (`dataset/`, `gray_images.zip`) are not included. The Colab account names and ids in the notebook cell metadata are blanked.

Copy of the Colab code of `IA_Thesis_G5` (2026-12-09) with two changes:

1. **One name picks the run.** Every notebook is the same file; cell 0.1 holds `RUN = "<name>"` and the dataset, classes, split method and classifier follow from it.
2. **The input is grayscale images, not PE files.** Steps ① → ④ run once on the main machine and produce a grayscale image set; Colab reads it and runs ⑤ → ⑨.
   The notebook still shows the 9 steps: ① → ④ display what the main machine recorded.

## The 8 runs

| `RUN` | Dataset | Classes | Split (⑤) | Classifier (⑦) |
|---|---|:-:|---|---|
| `Bodmas_8_Temporal` | BODMAS-8 | 8 | temporal | EfficientNetV2-B0 |
| `Bodmas_8_Random` | BODMAS-8 | 8 | random | EfficientNetV2-B0 |
| `Bodmas_5_EfficientNetV2_B0` | BODMAS-5 | 5 | random | EfficientNetV2-B0 |
| `Bodmas_5_CNN_BiLSTM` | BODMAS-5 | 5 | random | CNN–BiLSTM |
| `Bodmas_5_CNN_Capsule` | BODMAS-5 | 5 | random | CNN–Capsule |
| `Rawmal_EfficientNetV2_B0` | RawMal-TF | 5 | random | EfficientNetV2-B0 |
| `Rawmal_CNN_BiLSTM` | RawMal-TF | 5 | random | CNN–BiLSTM |
| `Rawmal_CNN_Capsule` | RawMal-TF | 5 | random | CNN–Capsule |

## Control run (2026-12-10)

| `RUN` | Dataset | Classes | Split (⑤) | Classifier (⑦) | Image of step ④ |
|---|---|:-:|---|---|---|
| `Bodmas_8_Temporal_PCA` | BODMAS-8 | 8 | temporal | EfficientNetV2-B0 | the PCA projection itself |

`Bodmas_8_Temporal` with one change. The 8 runs read the image projected onto the k components and rebuilt (H × W, bilinear resize). This run reads the
projection: one row per component (k × H), one linear grey scale per image, bicubic resize keeping the proportions, centred on a black 512 × 512 canvas
(`deepgray/pca.py`, `OUTPUTS["projection"]`). Same files, same ②, same split, same classifier.

**One input file from now on.** A set built from 2026-12-10 on is one folder of `dataset/anhxam.zip`; the notebook reads that zip and unpacks the folder of its run.

## Layout

```
IA_Thesis_G5_V2/
├── code/DeepGray_V2/                  shared code (deepgray/, effv2b0/, cnn_bilstm/, cnn_capsule/), DeepGray_V2.ipynb (master notebook)
├── code/train.py                      the group's training script (steps ⑤ → ⑨), called by the notebooks BODMAS/colab/<RQ1|Ablation|RQ2|RQ3/<CNN>|Other>/<run>/ (see BODMAS/colab/README.md) and RawMalTF/colab/<CNN>/<run>/, run = <Dataset>_<CNN>_<Split>_<Image>_<Condition>
├── dataset/anhxam.zip                 image sets built from 2026-12-10 on, one folder per set: bodmas8_pca/ (10,112 images)
├── BODMAS/
│   ├── dataset/Dataset_Bodmas_8/      gray_images.zip + image_table.csv + image_set.json   (10,112 images; BODMAS-5 = 5 classes of this set, 5,645 images)
│   └── colab/<RUN>/                   <RUN>.ipynb and results_<RUN>/   (5 runs + Bodmas_8_Temporal_PCA)
└── RawMalTF/
    ├── dataset/Dataset_Rawmal/        gray_images.zip + image_table.csv + image_set.json   (9,841 images)
    └── colab/<RUN>/                   <RUN>.ipynb and results_<RUN>/   (3 runs)
```

## Run on Colab

1. Open `<BODMAS|RawMalTF>/colab/<RUN>/<RUN>.ipynb` (its `RUN` is already set), or open `code/DeepGray_V2/DeepGray_V2.ipynb` and type the name in cell 0.1.
2. Runtime → Change runtime type → GPU, then Runtime → Run all.
3. Results are written to `<BODMAS|RawMalTF>/colab/<RUN>/results_<RUN>/`: `model.keras`, `results.json`, `image_list.csv`, `DONE.json`.

Other switches of cell 0.1: `RESUME = True` after a disconnection during the 50 epochs of CNN–BiLSTM / CNN–Capsule · `SAVE_IMAGES_ZIP = True` to keep the
train / val / test images of ⑥ in the results folder · `TRIAL = 40` for a quick trial on 40 images per class · `OVERRIDE = {"batch": 8}` when the GPU runs out of memory.

## Main machine: steps ① → ④

```
python code/DeepGray_V2/build_gray_images.py bodmas8 --source F:\BODMAS_8_category_57207_file --source F:\BODMAS_theo_category --source F:\DikeDataset\files --out BODMAS\dataset\Dataset_Bodmas_8
python code/DeepGray_V2/build_gray_images.py rawmal  --source F:\RawMal_TF_type_5lop --out RawMalTF\dataset\Dataset_Rawmal
```

Each command writes `images/<label>/*.png` (512 × 512), `image_table.csv`, `image_set.json` and `gray_images.zip`. Upload `gray_images.zip`, `image_table.csv` and
`image_set.json` to the same dataset folder on Drive (the loose `images/` folder stays on the main machine). `--workers N` builds the images in N processes.

A set of `anhxam.zip` is built with `--zip`: the set becomes the folder `<set name>/` of that file (the sets already in it are kept); upload that one file.

```
python code/DeepGray_V2/build_gray_images.py bodmas8_pca --source F:\BODMAS_8_category_57207_file --source F:\BODMAS_theo_category --source F:\DikeDataset\files --out <build folder>\bodmas8_pca --zip dataset\anhxam.zip
```

The files are those of the thesis runs: `code/DeepGray_V2/image_sets/kept_files_*.csv` lists the files that passed step ② there (BODMAS-8: 17,890 → 10,112;
RawMal-TF: 20,163 → 9,841), with their ② results; every file is checked against the SHA-256 recorded in the list before its image is built.
`--rerun-dedup` runs step ② in full instead.

Both sets were built with **Pillow 11.3.0**, the version of the earlier Colab runs (`pip install pillow==11.3.0` before a rebuild; the version is recorded in
`image_set.json`). The resize of step ④ depends on it: Pillow 11.3.0 and 12.3.0 give the same images, Pillow 13.0.0 gives images that differ by 1 gray level
when the image before the resize is larger than 512 px (measured 2026-12-09).
