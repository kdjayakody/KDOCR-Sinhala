"""Character set for KDOCR-Sinhala (188 classes, index 0 = CTC blank)."""
import json, string, unicodedata
from pathlib import Path

def _build() -> list[str]:
    sinhala = [chr(i) for i in range(0x0D81, 0x0DF5)
               if unicodedata.category(chr(i)) != "Cn"]
    return [""] + sinhala + list("\u200d " + string.ascii_letters
                                 + string.digits + string.punctuation)

#: Ordered class list. Index 0 is the CTC blank; order must never change
#: for a given weights file (see chars.json for the explicit mapping).
CHARS: list[str] = _build()
CHAR_TO_INDEX = {c: i for i, c in enumerate(CHARS)}

def load_chars_json() -> list[str]:
    """Load the explicit index->character mapping shipped with the package."""
    return json.loads((Path(__file__).with_name("chars.json"))
                      .read_text(encoding="utf-8"))

assert len(CHARS) == 188
