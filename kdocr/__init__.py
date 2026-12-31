"""KDOCR-Sinhala: printed/typed Sinhala OCR (CNN+CTC)."""
from .charset import CHARS
from .ocr import SinhalaOCR

__version__ = "0.1.0"
__all__ = ["CHARS", "SinhalaOCR", "__version__"]
