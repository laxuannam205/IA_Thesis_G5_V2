# DeepGray × EfficientNetV2-B0, 3 seeds

The 3-seed version of `CollabV2B0andDeepGrayPaperFinal`. Pipeline, parameters and source code are those of the original: `deepgray/` and `effv2b0/` are unchanged copies, only the notebook was edited.

## What a seed changes

`SEEDS = [1, 2, 3]` in cell 0.1. One seed drives every random step:

1. the files drawn in the classes above their cap (trojan 3,020 of 15,670, worm 3,010 of 5,137),
2. the augmented copies,
3. the 60 / 20 / 20 split,
4. the training (head initialization, dropout, shuffling).

The original section 2.7 changed only the training seed and kept one split.

## Run

1. Open `DeepGray_EffNetV2B0_Colab_3Seeds.ipynb` in Colab and select a GPU runtime.
2. *Runtime → Run all*.
3. After a disconnection, *Run all* again. Finished seeds are skipped, images already on Drive are reused, an interrupted training starts again from its first epoch.

To run one seed per session, set `SEEDS = [1]`, then `[2]`, then `[3]`. Section 2.7 averages every finished seed it finds on Drive.

The zip and the project folder are looked up in `IA_Thesis_G5...` and in `DoAn`. For another location, add the path to the lists in cell 0.1.

## Results

```
Result_CollabV2B0andDeepGrayPaper_3Seeds/
├── seed_1/  seed_2/  seed_3/
│   ├── stage1/              statistics, report, parameters, output_stage1/ (train, val, test)
│   └── stage2/run_01/       test scores, predictions, model, training curves, COMPLETE.json
├── multi_seed_summary.csv / .png    scores per seed, mean, standard deviation
├── f1_per_class_over_seeds.csv
├── seed_details.csv                 image counts, leakage index, best epoch, validation and test scores
└── multi_seed_report.md
```

A seed is finished when its `COMPLETE.json` exists. The notebook stops with a message when a finished seed was made with another configuration.

## Note on the scores

As in the original, the default follows the order of the paper: augmentation first, then the split. Copies of one file can be in both train and test, so the scores are higher than on unseen files. The leakage index of every seed is in `seed_details.csv`.
