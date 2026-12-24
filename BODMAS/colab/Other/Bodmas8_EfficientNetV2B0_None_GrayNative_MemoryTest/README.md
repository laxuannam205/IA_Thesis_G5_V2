# Bodmas8_EfficientNetV2B0_None_GrayNative_MemoryTest

A measurement, not a training run: peak GPU memory and time of one training step of the `train.py` model (EfficientNetV2-B0, `build()` and
`set_trainable()` of `IA_Thesis_G5_V2/code/train.py`, stage 1 and stage 2, float32 and mixed precision) on one grayscale image at its own size
(Nataraj width, no resize), batch 1. The sizes come from `grayscale_log.csv` of the group's `bodmas_gray.zip`.

Open `Bodmas8_EfficientNetV2B0_None_GrayNative_MemoryTest.ipynb` in Colab, pick a GPU runtime, **Runtime → Run all** (about 20 – 40 min). Nothing to edit.

| Item | Content |
|---|---|
| `Bodmas8_EfficientNetV2B0_None_GrayNative_MemoryTest.ipynb` | the notebook |
| `measurements/memory_steps.csv` | one row per measurement: image, H, W, pixels, stage, precision, status, peak_GB, step time |
| `measurements/memory_summary.json` | GPU, largest image that fits in stage 2 per precision, images over that limit per class |
| `measurements/memory_vs_pixels.png` | peak memory against pixels |
