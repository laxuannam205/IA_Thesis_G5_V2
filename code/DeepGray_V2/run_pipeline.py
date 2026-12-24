"""Steps ⑤ → ⑨ of one run without the notebook, from a grayscale image set built by build_gray_images.py.

    python run_pipeline.py Bodmas_5_EfficientNetV2_B0 --images <image set folder> --results <results folder>
    python run_pipeline.py Bodmas_8_Temporal_PCA --images <...>\\dataset\\anhxam.zip --results <results folder>
    python run_pipeline.py --list                                   # the run names

--images = the folder holding images/, image_table.csv and image_set.json (a gray_images.zip there is unpacked to --work first), or the zip itself:
gray_images.zip of the set, or anhxam.zip for a set that lives in it (only the folder of that set is unpacked).
--set name=value overrides one Config value (e.g. --set batch=8 --set epochs_paper=2); --max-per-class N = trial run on at most N images per class.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from deepgray import gray_input, pipeline, runs  # noqa: E402

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="DeepGray V2: steps ⑤ → ⑨ of one run")
    ap.add_argument("run", nargs="?", help="run name, e.g. Bodmas_5_EfficientNetV2_B0")
    ap.add_argument("--list", action="store_true", help="print the run names and exit")
    ap.add_argument("--images", help="folder of the grayscale image set, or its zip (gray_images.zip / anhxam.zip)")
    ap.add_argument("--results", help="results folder")
    ap.add_argument("--work", help="local folder for the unpacked set and the train / val / test tree (default: <results>/work)")
    ap.add_argument("--max-per-class", type=int, help="trial run: at most this many images per class")
    ap.add_argument("--resume", action="store_true", help="paper protocol: resume from the last saved epoch instead of training from scratch")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override one Config value (JSON value)")
    a = ap.parse_args()
    if a.list or not a.run:
        for row in runs.table():
            print("  ".join(f"{str(v):<28}" if k == "RUN" else f"{str(v):<10}" for k, v in row.items()))
        raise SystemExit(0)
    if not (a.images and a.results):
        raise SystemExit("--images and --results are required")
    override = {}
    for item in a.set:
        k, _, v = item.partition("=")
        try:
            override[k] = json.loads(v)
        except json.JSONDecodeError:
            override[k] = v
    work = pathlib.Path(a.work or pathlib.Path(a.results) / "work")
    info = runs.describe(a.run)
    member = info["image_member"] if pathlib.Path(a.images).is_file() else None        # a set of anhxam.zip is one folder of that zip
    images = gray_input.fetch(a.images, work / "gray_images" / info["image_set"], member)
    cfg = runs.config(a.run, results_dir=a.results, gray_images_dir=images, **override)
    print(f"RUN {info['name']}: {info['dataset']} · {len(info['classes'])} classes · {info['split']} split · {info['model_info']['title']}", flush=True)
    out = pipeline.run(cfg, images_root=work / info["name"], max_per_class=a.max_per_class, fresh=not a.resume,
                       extra={"run": info["name"], "dataset": info["dataset"]})
    for name in ("val", "test"):
        m = out[name]["metrics"]
        print(f"{name}: accuracy {m['accuracy']:.4f} · macro-F1 {m['f1_macro']:.4f}")
