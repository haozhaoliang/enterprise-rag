"""Bounded text ingestion, content deduplication and physical page provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.schemas import Document, TextUnit, digest, stable_id

TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
OFFICE_SUFFIXES = {".docx", ".xlsx", ".pptx"}


def normalize(text: str) -> str:
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _ocr_pdf(data: bytes, settings: Settings) -> list[str]:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "enterprise_rag.ocr_worker",
                settings.ocr_language,
            ],
            input=data,
            capture_output=True,
            timeout=settings.ocr_timeout,
            env={
                "PATH": ":".join(
                    [
                        str(Path(sys.executable).parent),
                        "/usr/local/bin",
                        "/opt/homebrew/bin",
                        "/usr/bin",
                    ]
                )
            },
        )
        payload = json.loads(result.stdout)
        if result.returncode or payload.get("error") or not isinstance(payload.get("pages"), list):
            raise RagError("OCR_FAILED", "PDF OCR could not be completed")
        return [str(page) for page in payload["pages"]]
    except subprocess.TimeoutExpired as exc:
        raise RagError("OCR_TIMEOUT", "PDF OCR exceeded its deadline") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RagError("OCR_FAILED", "OCR worker returned an invalid result") from exc


def _parse_office(suffix: str, data: bytes, settings: Settings) -> str:
    if not data.startswith(b"PK"):
        raise RagError("PARSE_FAILED", "Invalid Office Open XML signature")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "enterprise_rag.office_worker", suffix],
            input=data,
            capture_output=True,
            timeout=settings.office_timeout,
            env={"PATH": str(Path(sys.executable).parent)},
        )
        payload = json.loads(result.stdout)
        if result.returncode or payload.get("error") or not isinstance(payload.get("text"), str):
            raise RagError(
                str(payload.get("error", "PARSE_FAILED")),
                "Office document could not be parsed safely",
            )
        return str(payload["text"])
    except subprocess.TimeoutExpired as exc:
        raise RagError("PARSE_TIMEOUT", "Office parsing exceeded its deadline") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RagError("PARSE_FAILED", "Office parser returned an invalid result") from exc


def parse_bytes(name: str, data: bytes, settings: Settings) -> tuple[Document, list[TextUnit]]:
    suffix = Path(name).suffix.lower()
    if suffix not in TYPES or Path(name).name != name or not name or len(name) > 200:
        raise RagError("UNSUPPORTED_FORMAT", "Use a safe TXT, Markdown, PDF or OOXML filename")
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
        if settings.ocr_backend == "tesseract" and any(not text.strip() for text in texts):
            ocr_pages = _ocr_pdf(data, settings)
            if len(ocr_pages) != len(texts):
                raise RagError("OCR_FAILED", "OCR page count did not match the PDF")
            texts = [text if text.strip() else ocr_pages[i] for i, text in enumerate(texts)]
        warnings = [
            f"No text on physical page {i + 1}" for i, text in enumerate(texts) if not text.strip()
        ]
    elif suffix in OFFICE_SUFFIXES:
        texts = [_parse_office(suffix, data, settings)]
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
        raise RagError("NO_EXTRACTABLE_TEXT", "No extractable text after configured parsing/OCR")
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
            "parser_version": "office-v1" if suffix in OFFICE_SUFFIXES else "text-v1",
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
