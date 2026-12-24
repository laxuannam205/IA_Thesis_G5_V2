"""MAIN MACHINE · steps ① → ④: PE files → grayscale image set, the input of the Colab notebook (no TensorFlow needed, files are only read as bytes).

    python build_gray_images.py bodmas8 --source F:\\BODMAS_8_category_57207_file --source F:\\BODMAS_theo_category --source F:\\DikeDataset\\files
                                        --out <...>\\IA_Thesis_G5_V2\\BODMAS\\dataset\\Dataset_Bodmas_8
    python build_gray_images.py rawmal  --source F:\\RawMal_TF_type_5lop --out <...>\\IA_Thesis_G5_V2\\RawMalTF\\dataset\\Dataset_Rawmal

--source = folder with one sub-folder per class; it can be given several times: each class is then taken from the first folder that has it. Written to --out: images/<label>/*.png (512 × 512), image_table.csv, image_set.json and gray_images.zip.
Upload gray_images.zip (with image_table.csv and image_set.json) to the same folder of Drive IA_Thesis_G5_V2; the notebook reads it from there.

Sets from 2026-12-10 on (bodmas8_pca: the BODMAS-8 files with the PCA projection as the image of step ④) go into ONE zip, the single input file of the notebook:

    python build_gray_images.py bodmas8_pca --source F:\\BODMAS_8_category_57207_file --source F:\\BODMAS_theo_category --source F:\\DikeDataset\\files
                                            --out <build folder outside the Drive mirror>\\bodmas8_pca --zip <...>\\IA_Thesis_G5_V2\\dataset\\anhxam.zip

--zip = anhxam.zip: the set is written as the folder <set name>/ of that zip (the sets already in it are kept); upload that one file to IA_Thesis_G5_V2/dataset/.

Default: the files of the thesis run are taken from image_sets/kept_files_<set>.csv (they passed step ② in that run; ② is not repeated, every file is checked
against the SHA-256 recorded there). --rerun-dedup runs step ② in full with the rule of the set instead (slow; --file-list limits ① to the files of a CSV with the
columns label, filename; --timestamps = bodmas_metadata.csv for the first-seen times). --max-per-class N: trial run on at most N files per class.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from deepgray import pipeline, runs  # noqa: E402

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="DeepGray V2: steps ① → ④ on the main machine (PE files → grayscale image set)")
    ap.add_argument("image_set", choices=sorted(runs.IMAGE_SETS), help="which image set to build")
    ap.add_argument("--source", required=True, action="append", help="folder with one sub-folder per class (PE files); repeat for several folders")
    ap.add_argument("--out", required=True, help="folder of the image set (e.g. .../BODMAS/dataset/Dataset_Bodmas_8)")
    ap.add_argument("--zip", help="anhxam.zip: required for a set that lives in the shared zip (the set is written as the folder <set name>/ of this file)")
    ap.add_argument("--rerun-dedup", action="store_true", help="run step ② in full instead of taking the kept list of the thesis run")
    ap.add_argument("--file-list", help="with --rerun-dedup: CSV (label, filename) of the ① files")
    ap.add_argument("--timestamps", help="with --rerun-dedup: bodmas_metadata.csv (first-seen times)")
    ap.add_argument("--cache", help="with --rerun-dedup: folder for the step ② cache")
    ap.add_argument("--max-per-class", type=int, help="trial run: at most this many files per class")
    ap.add_argument("--workers", type=int, default=1, help="processes for steps ③ ④ (e.g. 6); the images are the same, only faster")
    a = ap.parse_args()

    code_dir = pathlib.Path(__file__).resolve().parent
    info = runs.IMAGE_SETS[a.image_set]
    if ("zip" in info) != bool(a.zip):
        raise SystemExit(f"{a.image_set}: " + ("--zip <path of anhxam.zip> is required (this set is one folder of the shared zip)" if "zip" in info
                                                 else "this set has a gray_images.zip of its own: do not give --zip"))
    override = {}
    if a.max_per_class:
        override["max_per_class"] = a.max_per_class
    if a.rerun_dedup:
        override.update(cache_dir=a.cache, pe_filter=True)
    cfg = runs.build_config(a.image_set, a.source if len(a.source) > 1 else a.source[0], code_dir, results_dir=str(pathlib.Path(a.out) / "step2") if a.rerun_dedup else None,
                            rerun_dedup=a.rerun_dedup, timestamp_file=a.timestamps, **override)
    if a.max_per_class and cfg.keep_list:
        raise SystemExit("--max-per-class needs --rerun-dedup (the kept list names exact files)")
    pipeline.build_gray_images(cfg, a.out, a.image_set, title=info["title"], input_files=info["input_files"], dedup_rule=info["dedup_rule"],
                               file_list=a.file_list, workers=a.workers, shared_zip=a.zip)
