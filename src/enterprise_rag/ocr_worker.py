"""Isolated optional PDF rasterization and Tesseract OCR worker."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    try:
        import pytesseract
        from PIL import Image

        language = sys.argv[1]
        with tempfile.TemporaryDirectory(prefix="enterprise-rag-ocr-") as folder:
            root = Path(folder)
            pdf = root / "input.pdf"
            prefix = root / "page"
            pdf.write_bytes(sys.stdin.buffer.read())
            rendered = subprocess.run(
                ["pdftoppm", "-png", "-r", "144", str(pdf), str(prefix)],
                capture_output=True,
                timeout=50,
            )
            if rendered.returncode:
                raise RuntimeError("PDF rasterization failed")
            images = sorted(
                root.glob("page-*.png"),
                key=lambda path: int(path.stem.rsplit("-", 1)[1]),
            )
            if not images:
                raise RuntimeError("PDF rasterization returned no pages")
            pages = []
            for image_path in images:
                with Image.open(io.BytesIO(image_path.read_bytes())) as image:
                    pages.append(pytesseract.image_to_string(image, lang=language))
        print(json.dumps({"pages": pages}, ensure_ascii=False))
        return 0
    except Exception:
        print(json.dumps({"error": "OCR_FAILED"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
