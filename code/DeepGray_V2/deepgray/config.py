"""Every parameter of the 9-step DeepGray pipeline in one place (shared by the notebook, build_gray_images.py and run_pipeline.py).
The defaults are the EfficientNetV2-B0 configuration; deepgray/runs.py fills in what differs for each of the 8 runs (dataset, split method, classifier).
V2 (2026-12-09): steps ① → ④ run on the main machine (build_gray_images.py) and write a grayscale image set; Colab reads that set (gray_images_dir) and runs ⑤ → ⑨."""
import dataclasses
import json
import pathlib
from typing import Optional


@dataclasses.dataclass
class Config:
    # ① Input data
    data_dir: object = ""                     # root folder: each sub-folder = 1 class (malware family, benign); a list of root folders is allowed (main machine):
                                              #   each class is then taken from the FIRST root that has a sub-folder with its name
    classes: Optional[list] = None            # names of the sub-folders to take; None = all
    timestamp_file: Optional[str] = None      # bodmas_metadata.csv (first seen); None = no timestamps (② keeps the smallest SHA-256, ⑤ splits at random)
    drop_list: Optional[str] = None           # CSV (columns filename, family) of files dropped from the trojan class right at ①; None = drop nothing
    keep_list: Optional[str] = None           # CSV (label, filename, + the ② results) = files that ALREADY PASSED ② in another run (e.g. BODMAS 8 classes): ① keeps exactly these files,
                                              #   ② does NOT de-duplicate again (keeps all, copies the ② results of that run). Used when dropping classes while keeping the files / images / split of the other classes
    reference_edges: Optional[str] = None     # jaccard_edges.csv of that run, reduced to the pairs inside keep_list (② report and visual check); None = none
    max_per_class: Optional[int] = None       # trial run: take at most this many random files per class; None = take all
    pe_filter: bool = True                    # ① keep only the files with an MZ header and a PE signature (2026-12-02). False: no filter (the file sets of the thesis runs,
                                              #   built before that filter existed)
    gray_images_dir: Optional[str] = None     # V2, Colab: folder of the grayscale image set built on the main machine (images/<label>/*.png + image_table.csv +
                                              #   image_set.json, unpacked from gray_images.zip): the input of the notebook instead of the PE files
    # ② De-duplication (SHA-256 → Jaccard on byte n-grams → filtering)
    n_gram: int = 16                          # n = 16 bytes, after BitShred
    threshold: float = 0.7                    # τ: J ≥ τ is a near-duplicate
    sensitivity_thresholds: tuple = (0.5, 0.6)   # extra runs for the sensitivity check (the table always has 0.5 / 0.6 / 0.7)
    k_minhash: int = 128                      # number of values in the MinHash signature
    minhash: str = "one_permutation"          # "one_permutation" (fast) or "k_hashes" (literal k hash functions, slow)
    keep_rule: str = "earliest"               # group representative: "earliest" (per the guideline) or "latest"
    mixed_label: str = "keep"                 # mixed-label groups: "keep" (keep the whole group, flag it), "within_class", or "drop" (remove the whole group; RawMal-TF)
    dedup_method: str = "union_find"          # "union_find" (the guideline: connected components, one representative per group, mixed_label decides the mixed groups)
                                              #   | "per_file" (2026-12-02, policy C′, BODMAS): J computed for EVERY candidate pair; a file is removed when it is a
                                              #   near-duplicate (J ≥ τ) of an already kept file of its class (earliest first), then every kept file that is a
                                              #   near-duplicate of a file of ANOTHER class is removed too; mixed_label is ignored. Slower step ② (nothing skipped)
    large_group: int = 50                     # groups with > 50 files: flagged for manual review
    drop_large_groups: bool = True            # False: large groups are kept whole until reviewed
    n_threads: int = 4                        # file-reading threads
    memory_mb: int = 2048                     # RAM budget for the n-gram sets when computing exact J
    n_pairs_to_view: int = 30                 # number of removed pairs shown for the visual check
    # ③ ④ Grayscale image, PCA
    variance: float = 0.95                    # PCA keeps 95 % of the variance
    image_size: int = 512                     # CNN input 512 × 512
    pca_output: str = "reconstruct"           # what step ④ writes (deepgray/pca.py, OUTPUTS): "reconstruct" (the thesis runs: rows projected onto the k components and
                                              #   back, the H × W image resized with bilinear interpolation) | "projection" (2026-12-10, the *_PCA image sets, the wording
                                              #   of the DeepGray paper: the projection itself, bicubic resize keeping the proportions, zero padding)
    build_all_images: bool = True             # True (2026-12-05): build the image of EVERY kept file right at step ④ into the image memory table (not kept in RAM) and send it
                                              #   to Drive, so a run stopped after ④ keeps them; False: build on demand in ⑥ (identical images)
    image_cache_dir: Optional[str] = None     # image memory table of ③ ④ (deepgray/image_cache.py, 2026-12-05): the 512 × 512 image of a file is saved there the first time it is
                                              #   built and reused by later runs (key = SHA-256 of the file content + PCA variance + image size + conversion code); None = off:
                                              #   every image is built from the bytes
    image_cache_local: Optional[str] = None   # Colab: folder on the LOCAL disk where the image memory table works; image_cache_dir (Drive) then only holds PACK files (a few
                                              #   large zips copied in one read each): reading one small file from Drive costs about 0.6 s. None: the table is the loose files
                                              #   of image_cache_dir (local machine)
    images_local_dir: Optional[str] = None    # Colab: ⑥ writes the images/<split>/<family>/ tree to this folder of the LOCAL disk, ⑦ → ⑨ read it there, and the results
                                              #   folder on Drive receives ONE file images.zip. None: the tree is written to <results_dir>/images/ (local machine)
    image_cache_verify: int = 10              # every run also rebuilds the first this many reused images from the bytes and compares them with the saved ones (0 = no check)
    # ⑥ Balancing
    undersample: bool = False                 # False: keep every file after ②; True: reduce every family to the smallest one
    augment_threshold: Optional[int] = 1000   # families with FEWER than this many files (after ②) get their train images augmented (same step); None = every family
    augment_cap: Optional[object] = "largest" # after augmentation no family may have more TRAIN images than the largest family's train images ("largest"); an int = that
                                              #   number; None = no limit (the rule before 2026-12-05). A family that would exceed it gets fewer cases per original
    # ⑤ Split
    split_ratio: tuple = (0.6, 0.2, 0.2)      # train / val / test inside each class (val = ⑧ epoch selection, test = ⑨ held out)
    split_method: str = "temporal"            # "temporal": by first-seen time (a class without timestamps at random with the seed) | "random": every class shuffled with the seed,
                                              #   timestamps ignored at ⑤ only (① ② still use them) — the random8 build of 2026-11-24, merged into this build on 2026-12-05
    # ⑥ Augmentation (train only): every original image yields all the cases below (see deepgray/augment.py)
    augmentation: dict = dataclasses.field(default_factory=lambda: {   # the 7 non-identity rotation–flip symmetries of the square = p4m with (u, v) = (0, 0)
        "p4m": [[0, 1], [0, 2], [0, 3],                # (m, r) of g(m, r) (Cohen & Welling, Eq. 4; the report's Eq. 5lop-d4): m = 0 → rotation by r quarter turns
                [1, 0], [1, 1], [1, 2], [1, 3]]})      #   m = 1 → mirror then r quarter turns. The Nisa transforms (T1, T2, T1T2, T3) can still be added as extra keys
    # ⑦ CNN: one of three packages next to deepgray/ (deepgray/classifier.py picks it from `model`)
    model: str = "effv2b0"                    # "effv2b0" (EfficientNetV2-B0, two-phase fine-tuning) | "cnn_bilstm" | "cnn_capsule" (Saxena & Das 2026, paper protocol)
    train_protocol: str = "two_phase"         # "two_phase" (effv2b0/train.py: the parameters below) | "paper" (cnn_bilstm / cnn_capsule train_like_paper: Adam lr_paper,
                                              #   epochs_paper fixed epochs, no early stopping, no class weight, no label smoothing, model = after the last epoch)
    image_channels: int = 3                   # 3: the grayscale PNG repeated to 3 channels (EfficientNetV2-B0, ImageNet weights) | 1: single channel (paper protocol)
    epochs_paper: int = 50                    # [paper protocol] 50 fixed epochs
    lr_paper: float = 1e-4                    # [paper protocol] Adam 1e-4
    resume_training: bool = True              # [paper protocol] the model + history are saved after EVERY epoch to <results_dir>/ckpt_training/; a re-run with the same
                                              #   configuration resumes from the next epoch (the notebook clears that folder first unless RESUME = True)
    weights: str = "imagenet"                 # "imagenet" (transfer learning) or "none" (from scratch)
    batch: int = 16                           # 16 for EfficientNetV2-B0, 32 for the paper protocol (set by deepgray/runs.py); reduce when the GPU runs out of memory
    dropout: float = 0.3                      # Dropout of the classification head
    label_smoothing: float = 0.1              # softens the one-hot labels (true label 0.9)
    class_weight: str = "balanced"            # "balanced" (w = N / (K·n): families with few train images get a large weight) or "none"
    epochs_phase_1: int = 10                  # phase 1: backbone frozen, head only (Adam)
    lr_phase_1: float = 1e-3
    patience_phase_1: int = 3                 # early stopping when the macro-F1 on the selection split has not improved for this many epochs
    unfreeze_from: str = "block6a"            # phase 2: unfreeze the backbone from this block ("block6a" light, "block5a" more, "top_conv" least)
    epochs_phase_2: int = 30                  # 0 = skip phase 2
    lr_phase_2: float = 1e-4                  # MUST be small: lr 1e-3 destroys the features once the backbone is unfrozen
    weight_decay: float = 0.01                # AdamW
    lr_final_ratio: float = 0.01              # cosine decay brings lr down to lr × this ratio at the end of phase 2
    patience_phase_2: int = 7
    mixed_precision: bool = False             # True: float16 compute on the GPU (faster, less memory); turn off if the loss becomes NaN
    select_split: Optional[str] = "val"       # split used for early stopping / epoch selection: "val" (⑧; test ⑨ stays the newest unseen samples),
                                              # "test" or None (no early stopping, run every epoch)
    seed: int = 42                            # fixes every random component
    # Output
    cache_dir: Optional[str] = None           # cache of step ② (SHA-256, MinHash, J): a re-run does not read the files again
    input_fingerprint: Optional[str] = None   # ② decision memory: a fingerprint of the raw-data source computed without reading the files (Colab: name + size + CRC-32 of every
                                              #   entry of the zip index). Same fingerprint as the saved run → no file is read; None → every file is compared by SHA-256
    cache_store_dir: Optional[str] = None     # ② feature store (Drive): the cache_dir files are copied back from there before a full ② run and copied out after it, so a full
                                              #   run with another rule or threshold on the same files reads nothing again. None = off (cache_dir only)
    dedup_memory_dir: Optional[str] = None    # decision memory of step ② (deepgray/dedup_memory.py, 2026-12-05): the pairs (i, j, J) of a full ② run are saved there and reused by a
                                              #   later run with the same input files (SHA-256 of every content), parameters and dedup.py; anything else: ② runs in full. None = off
    results_dir: Optional[str] = None         # where results are written; REQUIRED from ⑥ on (PNGs go to <here>/images/, ⑦ reads them from there)

    def sources(self):
        from .data import sources_from_dir
        if isinstance(self.data_dir, (list, tuple)):       # several roots: every class from the first root that holds it
            if not self.classes:
                raise ValueError("Config.classes must be given when data_dir is a list of folders")
            found = {c: next((pathlib.Path(r) / c for r in self.data_dir if (pathlib.Path(r) / c).is_dir()), None) for c in self.classes}
            missing = [c for c, p in found.items() if p is None]
            if missing:
                raise FileNotFoundError(f"No sub-folder for the classes {missing} in {list(self.data_dir)}")
            return [(p, c) for c, p in found.items()]
        return sources_from_dir(self.data_dir, self.classes)

    def to_dict(self):
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(self).items()}

    def save(self, path):
        pathlib.Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"Parameters not in Config: {unknown}")
        for k in ("sensitivity_thresholds", "split_ratio"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)
