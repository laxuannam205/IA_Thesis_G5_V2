# DeepGray_V2 · shared code of the 8 runs

| Path | Content |
|---|---|
| `DeepGray_V2.ipynb` | the notebook: set `RUN` in cell 0.1, Run all (steps ① → ④ read from the grayscale image set, ⑤ → ⑨ run on Colab) |
| `deepgray/runs.py` | the run names (8 thesis runs + the control run `Bodmas_8_Temporal_PCA`) → dataset, classes, split method, classifier, image set |
| `deepgray/gray_input.py` | grayscale image set: written after ④ on the main machine, read on Colab (a zip per set, or one folder of `dataset/anhxam.zip`) |
| `deepgray/classifier.py` | step ⑦: picks `effv2b0/`, `cnn_bilstm/` or `cnn_capsule/` from `Config.model` |
| `deepgray/data.py` `dedup.py` `grayscale.py` `pca.py` | steps ① ② ③ ④ (main machine) |
| `deepgray/split.py` `balance.py` `augment.py` | steps ⑤ ⑥ |
| `deepgray/image_loader.py` `evaluate.py` `save_results.py` `plots.py` | image input of ⑦, steps ⑧ ⑨, saved results, figures |
| `deepgray/config.py` | every parameter of the 9 steps |
| `effv2b0/` | EfficientNetV2-B0, ImageNet weights, two-phase fine-tuning |
| `cnn_bilstm/` `cnn_capsule/` | CNN–BiLSTM and CNN–Capsule of Saxena & Das (2026), paper protocol (Adam 1e-4, batch 32, 50 fixed epochs) |
| `image_sets/kept_files_*.csv` | the files that passed step ② in the thesis runs, with their ② results |
| `build_gray_images.py` | main machine: ① → ④, PE files → grayscale image set (`--zip <anhxam.zip>` for a set that lives in the shared zip) |
| `run_pipeline.py` | ⑤ → ⑨ of one run without the notebook: `python run_pipeline.py <RUN> --images <set folder or zip> --results <folder>` |

Step ④ has two outputs (`Config.pca_output`, `deepgray/pca.py`): `reconstruct` = the image projected onto the k components and rebuilt (the 8 thesis runs);
`projection` = the projection itself as the image (2026-12-10, image set `bodmas8_pca`, run `Bodmas_8_Temporal_PCA`).

Origin: `deepgray/` and `effv2b0/` are the files of `DeepGray_EfficientNetV2B0` (IA_Thesis_G5); `cnn_bilstm/` and `cnn_capsule/` are the packages of the
CNN–BiLSTM and CNN–Capsule builds, unchanged. New in V2: `runs.py`, `gray_input.py`, `classifier.py`, `pipeline.py` (rewritten), the notebook and the two scripts.
