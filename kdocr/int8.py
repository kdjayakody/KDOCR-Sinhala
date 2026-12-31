"""Loader for the SIOCR8V1 int8 binary weights format.

Layout (little-endian, no padding): 8-byte magic ``SIOCR8V1``, u32 training
step, u32 class count, one u32 Unicode codepoint per class (0 = CTC
blank), then 7 convolution blocks in network order. Each block: f32 output
scale, one f32 weight scale per output channel, one folded f32 bias per
output channel, signed int8 weights in OIHW order. BatchNorm is folded
into the conv weights. See docs/int8-format.md.
"""
import struct
from pathlib import Path

import numpy as np

from .charset import CHARS
from .model import CHANNELS, POOLS

MAGIC = b"SIOCR8V1"

def parse_int8(path):
    """Parse an SIOCR8V1 file.

    Returns (step, layers) where layers is a list of
    (dequantized float32 weight [co,ci,k,k], bias [co], pool) tuples
    usable by kdocr.numpy_infer without PyTorch.
    """
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError("Invalid OCR model file (bad magic)")
    step, n = struct.unpack_from("<II", data, 8)
    codepoints = struct.unpack_from("<%dI" % n, data, 16)
    if n != len(CHARS) or list(codepoints) != [ord(c) if c else 0 for c in CHARS]:
        raise ValueError("Model alphabet does not match this package")
    off = 16 + 4 * n
    layers = []
    for i, (ci, co) in enumerate(zip(CHANNELS, CHANNELS[1:])):
        k = 1 if i == 6 else 3
        off += 4  # output scale (only needed for true uint8 inference)
        scales = np.frombuffer(data, "<f4", co, off).copy(); off += 4 * co
        bias = np.frombuffer(data, "<f4", co, off).copy(); off += 4 * co
        q = np.frombuffer(data, np.int8, co * ci * k * k, off).copy()
        off += co * ci * k * k
        weight = (q.reshape(co, ci, k, k).astype(np.float32)
                  * scales[:, None, None, None])
        layers.append((weight, bias, POOLS[i]))
    if off != len(data):
        raise ValueError("Unexpected trailing data in model file")
    return step, layers
