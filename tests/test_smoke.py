"""Smoke tests. Run: python -m pytest tests/  (or plain python)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kdocr.charset import CHARS, load_chars_json
from kdocr.model import parameter_count

ROOT = Path(__file__).resolve().parent.parent

def test_charset():
    assert len(CHARS) == 188
    assert CHARS[0] == ""            # CTC blank
    assert "\u200d" in CHARS        # ZWJ preserved for conjuncts
    assert load_chars_json() == CHARS

def test_parameter_count():
    assert parameter_count() == 1_395_996

def test_int8_header():
    from kdocr.int8 import parse_int8
    step, layers = parse_int8(ROOT / "models" / "SinhalaOCR-v2-int8.bin")
    assert step == 6250
    assert len(layers) == 7
    assert layers[-1][0].shape == (188, 256, 1, 1)

def test_sample_ocr():
    """End-to-end on the bundled sample (numpy+Pillow only, no torch)."""
    from kdocr import SinhalaOCR
    ocr = SinhalaOCR.from_pretrained(ROOT / "models" / "SinhalaOCR-v2-int8.bin")
    assert ocr.read_page(ROOT / "examples" / "sample.png") == "පරීක්ෂණ සටහන්"

if __name__ == "__main__":
    test_charset(); test_parameter_count(); test_int8_header(); test_sample_ocr()
    print("all smoke tests passed")
