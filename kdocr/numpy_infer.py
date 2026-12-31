"""Torch-free forward pass over folded conv layers (numpy only)."""
import numpy as np

def _conv(x, w, b):
    """x [ci,h,w], w [co,ci,k,k] (k=3 pad 1, or k=1) -> [co,h,w]."""
    ci, h, wd = x.shape
    co, k = w.shape[0], w.shape[2]
    if k == 1:
        return (w.reshape(co, ci) @ x.reshape(ci, -1)
                + b[:, None]).reshape(co, h, wd)
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.empty((ci * 9, h * wd), dtype=np.float32)
    pos = 0
    for dy in range(3):
        for dx in range(3):
            cols[pos:pos + ci] = xp[:, dy:dy + h, dx:dx + wd].reshape(ci, -1)
            pos += ci
    wm = w.transpose(0, 2, 3, 1).reshape(co, -1)
    return (wm @ cols + b[:, None]).reshape(co, h, wd)

def _maxpool(x, ph, pw):
    c, h, w = x.shape
    h2, w2 = h // ph, w // pw
    return x[:, :h2 * ph, :w2 * pw].reshape(c, h2, ph, w2, pw).max(axis=(2, 4))

def forward(layers, x):
    """x float32 [1,32,W] -> logits [188,1,T]."""
    for i, (w, b, pool) in enumerate(layers):
        x = _conv(x, w, b)
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
            if pool:
                x = _maxpool(x, pool[0], pool[1])
    return x
