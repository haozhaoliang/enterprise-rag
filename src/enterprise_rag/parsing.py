"""Bounded text ingestion, content deduplication and physical page provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.schemas import Document, TextUnit, digest, stable_id

TYPES = {".txt": "text/plain", ".md": "text/markdown", ".pdf": "application/pdf"}


def normalize(text: str) -> str:
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def parse_bytes(name: str, data: bytes, settings: Settings) -> tuple[Document, list[TextUnit]]:
    suffix = Path(name).suffix.lower()
    if suffix not in TYPES or Path(name).name != name or not name or len(name) > 200:
        raise RagError("UNSUPPORTED_FORMAT", "Use a safe TXT, Markdown or PDF filename")
    if any(ord(c) < 32 for c in name) or "\\" in name:
        raise RagError("INVALID_INPUT", "Invalid filename")
    if len(data) > settings.max_file_bytes:
        raise RagError("LIMIT_EXCEEDED", "Document exceeds the file size limit")
    warnings: list[str] = []
    if suffix == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise RagError("PARSE_FAILED", "Invalid PDF signature")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "enterprise_rag.pdf_worker"],
                input=data,
                capture_output=True,
                timeout=settings.pdf_timeout,
                env={"PATH": str(Path(sys.executable).parent)},
            )
            payload = json.loads(result.stdout)
            if result.returncode or payload.get("error"):
                raise RagError(
                    payload.get("error", "PARSE_FAILED"), "PDF could not be parsed safely"
                )
            texts: list[str] = payload["pages"]
        except subprocess.TimeoutExpired as exc:
            raise RagError("PARSE_TIMEOUT", "PDF parsing exceeded its deadline") from exc
        except (ValueError, KeyError) as exc:
            raise RagError("PARSE_FAILED", "PDF parser returned an invalid result") from exc
        warnings = [
            f"No text on physical page {i + 1}" for i, text in enumerate(texts) if not text.strip()
        ]
    else:
        try:
            texts = [normalize(data.decode("utf-8-sig"))]
        except UnicodeError as exc:
            raise RagError("PARSE_FAILED", "Text must use UTF-8 encoding") from exc
        if "\x00" in texts[0] or data.startswith(b"%PDF-"):
            raise RagError("PARSE_FAILED", "Content does not match the text format")
    texts = [normalize(text) for text in texts]
    if not texts or len(texts) > 100 or any(len(t) > 200_000 for t in texts):
        raise RagError("LIMIT_EXCEEDED", "Extracted content exceeds document limits")
    if not any(t.strip() for t in texts):
        raise RagError("NO_EXTRACTABLE_TEXT", "No extractable text; OCR is not enabled")
    doc_id = digest(data)
    units = [
        TextUnit(
            unit_id=stable_id([doc_id, "parser-v1", i]),
            document_id=doc_id,
            text=text,
            page_number=i + 1 if suffix == ".pdf" else None,
        )
        for i, text in enumerate(texts)
    ]
    document = Document.model_validate(
        {
            "document_id": doc_id,
            "source_name": name,
            "aliases": [name],
            "media_type": TYPES[suffix],
            "content_sha256": stable_id(texts),
            "pages": len(texts),
            "warnings": warnings,
        }
    )
    return document, units


def ingest(input_dir: Path, settings: Settings) -> tuple[list[Document], list[TextUnit]]:
    root = safe_path(input_dir, settings.workspace)
    if not root.is_dir():
        raise RagError("INVALID_INPUT", "Input must be an existing directory")
    paths = sorted(root.iterdir(), key=lambda path: path.name)
    if not paths or len(paths) > settings.max_files:
        raise RagError("LIMIT_EXCEEDED", "Input needs 1 to 100 files within configured limits")
    documents: dict[str, Document] = {}
    units: list[TextUnit] = []
    total_bytes = total_chars = 0
    for path in paths:
        safe_path(path, root)
        if not path.is_file() or path.suffix.lower() not in TYPES:
            raise RagError("UNSUPPORTED_FORMAT", "Input contains an unsupported file or directory")
        size = path.stat().st_size
        total_bytes += size
        if size > settings.max_file_bytes or total_bytes > settings.max_total_bytes:
            raise RagError("LIMIT_EXCEEDED", "Input exceeds configured byte limits")
        with path.open("rb") as handle:
            data = handle.read(settings.max_file_bytes + 1)
        doc_id = digest(data)
        if doc_id in documents:
            previous = documents[doc_id]
            documents[doc_id] = previous.model_copy(
                update={"aliases": previous.aliases + [path.name]}
            )
            continue
        document, new_units = parse_bytes(path.name, data, settings)
        total_chars += sum(len(unit.text) for unit in new_units)
        if total_chars > settings.max_chars:
            raise RagError("LIMIT_EXCEEDED", "Extracted text exceeds the corpus limit")
        documents[doc_id] = document
        units.extend(new_units)
    return sorted(documents.values(), key=lambda doc: doc.document_id), units
