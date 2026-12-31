"""Command line: python -m kdocr IMAGE [--model PATH] [-o OUTPUT]"""
import argparse
from pathlib import Path

from .ocr import SinhalaOCR

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "SinhalaOCR-v2-int8.bin"

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kdocr",
                                description="Printed Sinhala OCR")
    p.add_argument("image", type=Path, help="printed page/line image")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help="weights file (.bin int8 or .pt fp32)")
    p.add_argument("-o", "--output", type=Path,
                   help="write text here instead of stdout")
    args = p.parse_args(argv)
    text = SinhalaOCR.from_pretrained(args.model).read_page(args.image)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
