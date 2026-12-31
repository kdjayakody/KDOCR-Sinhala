# KDOCR-Sinhala

Open-source OCR for **printed/typed Sinhala** text — books, PDFs, exam
papers, documents and screenshots. Not handwriting, not ancient
inscriptions.

A small CNN+CTC line recognizer (1,395,996 parameters) with two weight
files: fp32 PyTorch weights and a 1.4 MB int8 binary that runs with only
NumPy + Pillow — no PyTorch, no server, fully offline.

## Quickstart

```sh
pip install -r requirements.txt

# OCR a printed page image (int8 model, no PyTorch needed)
python -m kdocr examples/sample.png
# පරීක්ෂණ සටහන්

# fp32 weights (needs PyTorch: pip install torch)
python -m kdocr page.png --model models/SinhalaOCR-v2-fp32.pt -o out.txt
```

Python API:

```python
from kdocr import SinhalaOCR

ocr = SinhalaOCR.from_pretrained("models/SinhalaOCR-v2-int8.bin")
print(ocr.read_page("page.png"))   # lines joined by newlines
```

Input may be dark text on a light background or light text on dark; the
background is detected automatically. Pages are split into text lines by
horizontal projection, so the current version assumes printed, roughly
horizontal, single-column text.

## Model

| | |
|---|---|
| Architecture | CNN+CTC: 6 conv blocks (3×3 conv, BatchNorm, ReLU; channels 32/64/128/192/256/256, max-pool after blocks 1–5) + 1×1 conv head |
| Parameters | 1,395,996 |
| Input | grayscale text line, height 32, width downsampled ×4 |
| Output | 188 classes: CTC blank + Sinhala codepoints + ZWJ + space + ASCII letters/digits/punctuation (see `kdocr/chars.json`) |
| Training | 200,000 synthetic printed lines (6,250 steps × batch 32, Tesla T4), rendered with HarfBuzz shaping from Noto Sans Sinhala, Noto Serif Sinhala, Abhaya Libre and Noto Sans (all SIL Open Font License), with blur/noise/JPEG/rotation augmentation |
| Decoding | CTC greedy decode, ZWJ preserved for conjunct letters (බැඳි අකුරු) |

### Model files

| File | Size | SHA-256 |
|---|---:|---|
| `models/SinhalaOCR-v2-fp32.pt` | 5,606,101 B | `812cb8e4b81fa8dbaa647b81596a220b0b43a14daa97836f573216c44a562d8b` |
| `models/SinhalaOCR-v2-int8.bin` | 1,403,676 B | `9d8a9e0dd2d45f085090046785a6f19341def937e57056e338db6fb7f987cd56` |

The int8 file uses the documented `SIOCR8V1` format
([docs/int8-format.md](docs/int8-format.md)): static post-training
quantization, BatchNorm folded, calibrated on 256 synthetic lines.

## Evaluation — read the caveats

Measured on the first pages of two similar Sri Lanka Parliament Act PDF
covers (Acts 26 and 28, 216 dpi, manual transcription, 1,043 codepoints):

| Model | Codepoint CER | Grapheme CER | WER |
|---|---:|---:|---:|
| fp32 | 13.52% (141/1043) | 15.82% | 27.38% |
| int8 | 13.42% (140/1043) | 15.71% | 26.79% |
| Tesseract.js `sin` fast (baseline) | 14.48% | 18.29% | 29.76% |

Honest limits of these numbers:

- **Two similar cover pages only.** This is a smoke-test-sized evaluation,
  not a general benchmark. Scans, exam papers, tables, multi-column
  layouts and photographs are not yet evaluated.
- An independent re-render of the same covers (different PDF renderer and
  resize path) measured int8 CER at 18.50%, so rendering/preprocessing
  details move the number. Treat ~13–19% CER on cover-like pages as the
  current range, and measure on your own documents before relying on it.
- Training data is 100% synthetic font renders; real print degradation
  (broken type, show-through, uneven inking) is only approximated by
  augmentation.

## Limitations

- Printed/typed Sinhala only; handwriting will not read reliably.
- Single-column, roughly horizontal pages; skew, columns, tables and
  mixed layouts need better segmentation.
- Digits and small-font lines are known weak spots.
- No language model / beam search yet — greedy CTC only.

## Repository layout

```
kdocr/      package: charset, model definition, preprocessing,
            int8 loader, NumPy inference, OCR API + CLI
models/     fp32 .pt and int8 .bin weights + SHA256SUMS
examples/   sample image + expected output
docs/       int8 binary format specification
tests/      smoke tests (python tests/test_smoke.py)
```

Training code is not included in this initial contribution; the weights,
inference code and format documentation are.

## Licence

Apache License 2.0 — see [LICENSE](LICENSE). Model weights and code are
contributed by Hasindu Sanahas and KDOCR-Sinhala contributors. Training
fonts are SIL Open Font License (Noto family, Abhaya Libre); no font
files are redistributed here.
