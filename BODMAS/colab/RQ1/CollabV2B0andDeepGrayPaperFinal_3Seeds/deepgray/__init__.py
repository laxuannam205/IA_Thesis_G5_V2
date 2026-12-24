# -*- coding: utf-8 -*-
"""deepgray: Stage 1 of the DeepGray project (binary file -> 512x512 grayscale image -> train/val/test).

This package deliberately imports NOTHING when loaded (joblib worker processes only need to load the module they use, without pulling in
matplotlib or TensorFlow). Use: `from deepgray import config, sources, images, splitting, export, stats`.

    config        configuration + constants of the paper + run context (Ctx)
    utils         coded errors, seeds, reading/writing, sync to Drive, annotated parameter tables
    charts        chart style shared by both stages
    sources       Step 0: scan zip/directory, assign labels, class plan (cap/target)
    images        Steps 1-4: bytes -> 2D matrix -> grayscale image -> PCA -> resize 512x512
    augmentation  Steps 6-7: Keras ImageDataGenerator-style augmentation engine (scipy.ndimage)
    splitting     Steps 5-7: select classes, augment, split train/val/test
    export        export output_stage1 (train/val/test), final checks, report.json
    stats         tables and charts of Stage 1
    inventory     check that every result file exists on Drive
"""
