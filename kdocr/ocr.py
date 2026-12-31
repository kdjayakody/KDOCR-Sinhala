"""High-level OCR API.

Example:
    from kdocr import SinhalaOCR
    ocr = SinhalaOCR.from_pretrained("models/SinhalaOCR-v2-int8.bin")
    print(ocr.read_page("page.png"))
"""
from pathlib import Path

import numpy as np

from .charset import CHARS
from .preprocess import line_crops, load_grayscale, prepare_line, to_ink_bright

def _greedy_decode(logits: np.ndarray) -> str:
    """CTC greedy decode: argmax, collapse repeats, drop blank (index 0)."""
    seq = logits[:, 0].argmax(axis=0)
    out, prev = [], -1
    for i in seq:
        if i != prev and i != 0:
            out.append(CHARS[i])
        prev = i
    return "".join(out)

class SinhalaOCR:
    """Printed/typed Sinhala OCR. Supports .bin (no torch) and .pt."""

    def __init__(self, forward_fn, step=None):
        self._forward = forward_fn
        self.step = step

    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        if path.suffix == ".bin":
            from .int8 import parse_int8
            from .numpy_infer import forward
            step, layers = parse_int8(path)
            return cls(lambda x: forward(layers, x), step)
        if path.suffix == ".pt":
            return cls._from_torch(path)
        raise ValueError("Model path must end in .bin or .pt")

    @classmethod
    def _from_torch(cls, path):
        import torch
        from .model import build_model
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["chars"] != CHARS:
            raise ValueError("Checkpoint alphabet does not match this package")
        net = build_model().eval()
        net.load_state_dict(ckpt["net"])
        def run(x):
            with torch.inference_mode():
                return net(torch.from_numpy(x[None]))[0].numpy()
        return cls(run, ckpt.get("step"))

    def read_line(self, crop: np.ndarray) -> str:
        """OCR one ink-bright line crop (uint8 grayscale)."""
        return _greedy_decode(self._forward(prepare_line(crop)))

    def read_page(self, image_path) -> str:
        """OCR a printed page image; returns lines joined by newlines."""
        page = to_ink_bright(load_grayscale(image_path))
        return "\n".join(self.read_line(c) for c in line_crops(page))
