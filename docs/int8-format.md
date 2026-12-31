# SIOCR8V1 int8 binary format

All fields little-endian, no padding.

| Field | Type | Notes |
|---|---|---|
| magic | 8 bytes | `SIOCR8V1` |
| training step | u32 | 6250 for v2 |
| class count | u32 | 188 |
| codepoints | u32 x 188 | Unicode codepoint per class, 0 = CTC blank |
| 7 conv blocks | see below | network order |

Each conv block: f32 output scale, one f32 weight scale per output
channel, one folded f32 bias per output channel, signed int8 weights in
OIHW order (zero point 0). Channels: 1->32->64->128->192->256->256->188.
First six kernels are 3x3 with padding 1 and ReLU; the last is 1x1.
Max-pool after blocks 1-5 (2x2, 2x2, 2x1, 2x1, 2x1; stride = kernel).

BatchNorm is folded into the conv weights before quantization. Static
post-training quantization calibrated on 256 synthetic lines. For true
uint8 inference: input scale 1/255, hidden activations uint8 zero point 0,
output zero point 128, int32 accumulation, round-to-nearest-even and
saturate. The reference loader in `kdocr/int8.py` dequantizes weights and
runs float activations, which measured the same cover CER as the uint8
path within one edit.
