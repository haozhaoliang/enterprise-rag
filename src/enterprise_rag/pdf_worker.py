"""Short-lived PDF parser, invoked with bounded input by the ingestion service."""

import io
import json
import sys

from pypdf import PdfReader


def main() -> None:
    try:
        data = sys.stdin.buffer.read(10 * 1024 * 1024 + 1)
        if len(data) > 10 * 1024 * 1024:
            print(json.dumps({"error": "LIMIT_EXCEEDED"}))
            return
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            print(json.dumps({"error": "PARSE_FAILED"}))
            return
        if len(reader.pages) > 100:
            print(json.dumps({"error": "LIMIT_EXCEEDED"}))
            return
        pages: list[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if len(text) > 200_000 or sum(map(len, pages)) + len(text) > 2_000_000:
                print(json.dumps({"error": "LIMIT_EXCEEDED"}))
                return
            pages.append(text)
        print(json.dumps({"pages": pages}))
    except Exception:
        print(json.dumps({"error": "PARSE_FAILED"}))


if __name__ == "__main__":
    main()
