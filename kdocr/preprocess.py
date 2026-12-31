"""Page preprocessing and line segmentation (numpy + Pillow only).

The model reads one text line at a time: grayscale, ink bright on dark,
resized to height 26 and padded to height 32. Pages may be dark text on a
light background (normal print) or light text on dark; the background is
detected from the image border.
"""
import numpy as np
from PIL import Image

def load_grayscale(path) -> np.ndarray:
    """Load an image as a uint8 grayscale array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))

def to_ink_bright(page: np.ndarray) -> np.ndarray:
    """Return the page with ink bright on a dark background."""
    border = np.concatenate([page[0], page[-1], page[:, 0], page[:, -1]])
    return page if np.median(border) < 128 else 255 - page

def line_crops(ink_page: np.ndarray):
    """Yield text-line crops via horizontal projection segmentation.

    Assumes printed, roughly horizontal, single-column text. Rules,
    logos and table borders can be picked up as lines.
    """
    mask = (ink_page > 95).sum(axis=1) > ink_page.shape[1] * 0.005
    # Vertical morphological close (kernel height 5): dilate then erode.
    dil = mask.copy()
    for s in (1, 2):
        dil[s:] |= mask[:-s]; dil[:-s] |= mask[s:]
    ero = dil.copy()
    for s in (1, 2):
        ero[s:] &= dil[:-s]; ero[:-s] &= dil[s:]
        ero[:s] = False; ero[-s:] = False
    edges = np.flatnonzero(np.diff(np.r_[0, ero, 0]))
    for first, last in edges.reshape(-1, 2):
        if last - first < 6:
            continue
        crop = ink_page[first:last]
        cols = np.flatnonzero((crop > 95).any(axis=0))
        if len(cols):
            yield crop[:, cols[0]:cols[-1] + 1]

def _area_weights(in_n: int, out_n: int) -> np.ndarray:
    scale = in_n / out_n
    weights = np.zeros((out_n, in_n), np.float32)
    for o in range(out_n):
        lo, hi = o * scale, (o + 1) * scale
        for i in range(int(np.floor(lo)), min(in_n, int(np.ceil(hi)))):
            weights[o, i] = max(0.0, min(hi, i + 1) - max(lo, i)) / scale
    return weights

def prepare_line(crop: np.ndarray) -> np.ndarray:
    """Resize a line crop to the model input: float32 [1, 32, W] in 0..1.

    Area-averaging resize (cv2.INTER_AREA equivalent), matching the
    preprocessing the model was evaluated with.
    """
    width = max(4, round(crop.shape[1] * 26 / crop.shape[0]))
    a = crop.astype(np.float32)
    if a.shape[0] != 26:
        a = _area_weights(a.shape[0], 26) @ a
    if a.shape[1] != width:
        a = a @ _area_weights(a.shape[1], width).T
    return (np.pad(a, ((3, 3), (4, 4))) / 255.0)[None]
