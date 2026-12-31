"""CNN+CTC model definition (PyTorch).

Architecture: 6 conv blocks (Conv 3x3, no bias -> BatchNorm -> ReLU,
max-pool after blocks 1-5) with channels 32/64/128/192/256/256, then a
1x1 conv head to 188 classes. Input is a grayscale text line of height 32;
the width is downsampled by 4, giving one CTC timestep per 4 input pixels.
Total parameters: 1,395,996.
"""
from .charset import CHARS

CHANNELS = (1, 32, 64, 128, 192, 256, 256, len(CHARS))
POOLS = [(2, 2), (2, 2), (2, 1), (2, 1), (2, 1), None, None]
INPUT_HEIGHT = 32

def parameter_count() -> int:
    """Trainable parameter count, computed without importing torch."""
    total, ci = 0, 1
    for co in CHANNELS[1:-1]:
        total += co * ci * 9 + 2 * co  # conv weights + BN gamma/beta
        ci = co
    return total + len(CHARS) * ci + len(CHARS)

def build_model():
    """Build the torch.nn.Module. Requires PyTorch."""
    import torch
    from torch import nn
    layers, ci = [], 1
    for co, pool in zip(CHANNELS[1:-1], POOLS):
        layers += [nn.Conv2d(ci, co, 3, padding=1, bias=False),
                   nn.BatchNorm2d(co), nn.ReLU()]
        if pool:
            layers.append(nn.MaxPool2d(pool))
        ci = co
    return nn.Sequential(*layers, nn.Conv2d(ci, len(CHARS), 1))
