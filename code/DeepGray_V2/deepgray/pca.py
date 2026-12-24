"""Step ④ · PCA keeping 95% of the variance (each image row = 1 sample), then resize to 512 × 512.
Two outputs (Config.pca_output): "reconstruct" = the image projected and rebuilt (the thesis runs) · "projection" = the projection itself (2026-12-10, see OUTPUTS)."""
import time

import numpy as np
from PIL import Image

from .grayscale import bytes_to_grayscale
from .data import read_bytes


def pca_keep_variance(image, threshold=0.95):
    """PCA on one image (each row = 1 sample with W dimensions). Returns (reconstructed image H × W, k, cumulative variance ratio)."""
    Xc = image.astype(np.float64)
    mean = Xc.mean(axis=0)
    Xc -= mean                                             # 1) subtract the column means
    C = Xc.T @ Xc / max(len(Xc) - 1, 1)                    # 2) covariance matrix W × W
    eigval, eigvec = np.linalg.eigh(C)                     # 3) eigenvalues & eigenvectors
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = np.clip(eigval[order], 0, None), eigvec[:, order]
    if eigval.sum() == 0:                                  # "flat" image: every row identical
        return image.copy(), 0, np.ones(1)
    ratio = np.cumsum(eigval) / eigval.sum()
    k = min(int(np.searchsorted(ratio, threshold)) + 1, len(ratio))   # 4) number of directions to keep
    V = eigvec[:, :k]
    Z = Xc @ V                                             # 5) compress:    H × W -> H × k
    del Xc                                                 #    (an 80 MB file = a 650 MB matrix: never hold two copies)
    X_new = Z @ V.T                                        #    reconstruct: H × k -> H × W
    X_new += mean
    np.clip(X_new, 0, 255, out=X_new)
    return np.rint(X_new, out=X_new).astype(np.uint8), k, ratio


def resize_square(image, size=512):
    """Resizes the image to size × size (bilinear interpolation)."""
    return np.asarray(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR))


def image_from_bytes(b, variance=0.95, size=512):
    """Steps ③ + ④ for the bytes of one file (uint8 array): grayscale -> PCA -> size × size. Returns (uint8 image, k)."""
    a_pca, k, _ = pca_keep_variance(bytes_to_grayscale(b)[0], variance)
    return resize_square(a_pca, size), k


def image_of_file(path, variance=0.95, size=512):
    """Steps ③ + ④ for one file: bytes -> grayscale -> PCA -> size × size. Returns (uint8 image, k)."""
    return image_from_bytes(read_bytes(path), variance, size)


# =====================================================================================================================
# 2026-12-10 · second output of step ④: the projection itself (Config.pca_output = "projection", the *_PCA image sets)
# =====================================================================================================================
# The DeepGray paper (Polsani, Jiang & Liu, FLAIRS-37, 2024, section "Principal Component Analysis") keeps the components holding 95 % of the variance, then
# "compressed the images by projecting them onto the selected principal components. This step transformed the original 2D vector of the grayscale image into a
# more compact, lower-dimensional vector", and "resized the compressed images to a consistent size of 512x512 pixels by utilizing the bicubic interpolation
# method with zero padding". pca_keep_variance above projects AND projects back (an H × W image again, the thesis runs); the functions below stop at the
# projection. The paper does not say how the projected values become grey levels, where the padding goes or which way the array is laid out; the choices made
# here are written in OUTPUTS["projection"] and recorded in the identity card of every image set built with them.
OUTPUTS = {
    "reconstruct": "PCA keeping {variance:.0%} of the variance (each row of the image = 1 sample), the rows projected onto the k components and back "
                   "(H × W again), bilinear resize to {size}×{size}",
    "projection": "PCA keeping {variance:.0%} of the variance (each row of the image = 1 sample), the projection itself is the image: one row per component "
                  "(first component on top), one column per row of the grayscale image (k × H); one linear grey scale per image (lowest value 0, highest 255); "
                  "bicubic resize keeping the proportions (longer side {size}); centred on a black {size}×{size} canvas (zero padding)",
}


def pca_scores(image, threshold=0.95):
    """PCA on one image (each row = 1 sample with W dimensions), stopped at the projection. Returns (scores H × k, k, cumulative variance ratio).
    Same components and same k as pca_keep_variance. The solver returns each component with an arbitrary sign; the reconstruction does not depend on it,
    the projection does, so the sign is fixed here: the entry of largest absolute value of every component is made positive."""
    Xc = image.astype(np.float64)
    Xc -= Xc.mean(axis=0)                                  # 1) subtract the column means
    C = Xc.T @ Xc / max(len(Xc) - 1, 1)                    # 2) covariance matrix W × W
    eigval, eigvec = np.linalg.eigh(C)                     # 3) eigenvalues & eigenvectors
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = np.clip(eigval[order], 0, None), eigvec[:, order]
    if eigval.sum() == 0:                                  # "flat" image: every row identical, nothing to project
        return np.zeros((len(Xc), 0)), 0, np.ones(1)
    ratio = np.cumsum(eigval) / eigval.sum()
    k = min(int(np.searchsorted(ratio, threshold)) + 1, len(ratio))   # 4) number of directions to keep
    V = eigvec[:, :k]
    V = V * np.where(V[np.abs(V).argmax(axis=0), np.arange(k)] < 0, -1.0, 1.0)   #    fixed sign of every component
    return Xc @ V, k, ratio                                # 5) compress: H × W -> H × k (no way back)


def scores_to_image(Z, size=512):
    """Projection H × k -> uint8 image size × size (OUTPUTS["projection"]): laid out k × H, one linear grey scale for the whole array, bicubic resize keeping
    the proportions so that the longer side is `size`, centred on a canvas of zeros. A projection without any value (k = 0) or with one single value gives the
    empty (black) canvas."""
    canvas = np.zeros((size, size), np.uint8)
    A = np.asarray(Z, np.float64).T                        # one row per component, one column per row of the grayscale image
    if A.size == 0 or A.max() == A.min():
        return canvas
    grey = np.rint(255.0 * (A - A.min()) / (A.max() - A.min())).astype(np.uint8)
    h, w = grey.shape
    scale = size / max(h, w)
    new_h, new_w = max(1, int(np.floor(h * scale + 0.5))), max(1, int(np.floor(w * scale + 0.5)))
    resized = np.asarray(Image.fromarray(grey).resize((new_w, new_h), Image.Resampling.BICUBIC))
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def build_image(b, variance=0.95, size=512, output="reconstruct"):
    """Steps ③ + ④ for the bytes of one file with the chosen output of step ④ (Config.pca_output). Returns (uint8 image size × size, k).
    "reconstruct" is image_from_bytes, unchanged."""
    if output == "reconstruct":
        return image_from_bytes(b, variance, size)
    if output == "projection":
        Z, k, _ = pca_scores(bytes_to_grayscale(b)[0], variance)
        return scores_to_image(Z, size), k
    raise ValueError(f"Config.pca_output must be one of {sorted(OUTPUTS)}, not {output!r}")


class ImageStore(dict):
    """Store of 512 × 512 images: ImageStore[row index] = image. The image of a file is built (steps ③ + ④) the first time it is needed, then kept.
    The balancing rule of step ⑥ reads only the per-class counts, so the files dropped by the version-1 undersampling (off) never go through PCA: identical result, much faster.
    Augmented images (step ⑥): rebuild[index] = function recreating the image from its original; built every time it is needed, not kept
    (6,720 images of 512 × 512 are 1.8 GB of RAM); assigning images[index] = image directly keeps it like a plain dict.
    keep: None = keep every original image built; a set of indices = keep only the images of these rows, the others are built, returned and dropped
    (every 10,000 images of 512 × 512 are 2.6 GB of RAM; only the original train images of the families augmented in the same step need to be kept).
    cache: an image_cache.ImageCache = the image memory table (2026-12-05). The image of a file is first looked up there by the SHA-256 of the file content;
    it is built (③ + ④) only when it is not there, then saved for the later runs. None = every image is built from the bytes (the behaviour before)."""

    def __init__(self, table, variance=0.95, size=512, keep=None, cache=None):
        super().__init__()
        self.path, self.variance, self.size = table.path.to_dict(), variance, size
        self.k = {}
        self.rebuild = {}
        self.keep = keep
        if cache is not None and (cache.variance, cache.size) != (variance, size):
            raise ValueError(f"The image memory table was opened for PCA {cache.variance:g} / {cache.size} px, not for {variance:g} / {size} px")
        self.cache = cache

    def __missing__(self, i):
        if i in self.rebuild:
            return self.rebuild[i]()
        a, self.k[i] = (self.cache.get(self.path[i]) if self.cache is not None      # image memory table: reused when already built, else built and added
                        else image_of_file(self.path[i], self.variance, self.size))
        if self.keep is None or i in self.keep:
            self[i] = a
        return a

    def build(self, indices, report_every=500):
        """Builds the images of the rows `indices` in advance (prints progress)."""
        todo = [i for i in indices if i not in self]
        t0 = time.time()
        for n, i in enumerate(todo, 1):
            self[i]
            if n % report_every == 0 or n == len(todo):
                print(f"  built the images of {n:,}/{len(todo):,} files · {time.time() - t0:.0f} s", flush=True)


def images_for_table(table, variance=0.95, size=512, report_every=500):
    """Every file of table -> dict IMAGES[row index] = size × size image, and a Series k (number of PCA directions kept)."""
    IMAGES, k_col, t0 = {}, {}, time.time()
    for n, (i, p) in enumerate(table.path.items(), 1):
        IMAGES[i], k_col[i] = image_of_file(p, variance, size)
        if n % report_every == 0 or n == len(table):
            print(f"  processed {n:,}/{len(table):,} files · {time.time() - t0:.0f} s", flush=True)
    return IMAGES, k_col
