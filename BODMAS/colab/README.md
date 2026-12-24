# BODMAS-8 runs, by research question

One folder per question of the thesis; every run folder holds its notebook (`<run>.ipynb`), a `README.md` and its results folders `results_<run>_…`.
Run name = `<Dataset>_<CNN>_<Split>_<Image>_<Condition>`. A notebook used by two questions is stored once, in the first one (marked *shared*).

| Folder | Question | Runs (seeds used) |
|---|---|---|
| `RQ1/` | Paper vs. augment-first vs. split-first (BODMAS random, EfficientNetV2-B0, grayscale) | `Bodmas8_EfficientNetV2B0_Random_PCAFull_DeepGrayPaper` (both orders, `aug-split` and `split-aug`, in one run; 1 seed) |
| `Ablation/` | 256 × 256 vs. 512 × 512, PCA-512, no augmentation, raw native H × W (BODMAS random, EfficientNetV2-B0; 1 seed) | `…_Random_Gray256_Augment` (*shared* with RQ2) · `…_Random_Gray512_Augment` · `…_Random_PCA512_Augment` · `…_Random_Gray256_NoAugment` (*shared* with RQ3) · `…_Random_GrayNative_NoAugment` |
| `RQ2/` | Temporal vs. random split (EfficientNetV2-B0, grayscale; 3 seeds) | `Bodmas8_EfficientNetV2B0_Temporal_Gray256_Augment`; random: `Ablation/Bodmas8_EfficientNetV2B0_Random_Gray256_Augment` |
| `RQ3/<CNN>/` | Grayscale vs. GEM, EfficientNetV2-B0 vs. ResNet-50, no augmentation (3 seeds; RawMal-TF runs in `RawMalTF/colab/<CNN>/`) | `RQ3/EfficientNetV2B0/Bodmas8_EfficientNetV2B0_Random_GEM_NoAugment` · `RQ3/ResNet50/Bodmas8_ResNet50_Random_GEM_NoAugment` · `RQ3/ResNet50/Bodmas8_ResNet50_Random_Gray256_NoAugment`; EfficientNetV2-B0 grayscale: `Ablation/Bodmas8_EfficientNetV2B0_Random_Gray256_NoAugment` |
| `Other/` | Not in the thesis table | `Bodmas8_EfficientNetV2B0_Random_GrayResized_NoAugment` (224 px) · `Bodmas8_EfficientNetV2B0_None_GrayNative_MemoryTest` (GPU memory measurement, no training) |
