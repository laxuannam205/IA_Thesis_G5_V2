"""Step ③ · Grayscale image: each byte = 1 pixel (0 = black, 255 = white), keeping the true width × height ratio."""
import numpy as np

WIDTH_TABLE = [   # (file smaller than ... bytes -> W = ...): Nataraj et al. (2011)
    (10 * 1024, 32), (30 * 1024, 64), (60 * 1024, 128), (100 * 1024, 256),
    (200 * 1024, 384), (500 * 1024, 512), (1024 * 1024, 768), (float("inf"), 1024),
]


def choose_width(n_bytes):
    """Width W looked up from the file size (table of Nataraj et al., 2011)."""
    for limit, W in WIDTH_TABLE:
        if n_bytes < limit:
            return W


def image_shape(n_bytes):
    """(W, H) of the grayscale image: H = ⌈n_bytes / W⌉."""
    W = choose_width(n_bytes)
    return W, int(np.ceil(n_bytes / W))


def bytes_to_grayscale(b):
    """1-D byte array -> grayscale image H × W (each byte = 1 pixel), keeping the W : H ratio.
    The last row is zero-padded when incomplete. Returns (image, number of padded zero bytes)."""
    W, H = image_shape(len(b))
    n_pad = H * W - len(b)
    return np.concatenate([b, np.zeros(n_pad, np.uint8)]).reshape(H, W), n_pad
