"""Isolated, bounded text extraction for trusted Office Open XML packages."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from datetime import date, datetime, time
from typing import Any

MAX_MEMBERS = 5_000
MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_MEMBER_BYTES = 20 * 1024 * 1024


def _clean(value: object) -> str:
    if isinstance(value, (date, datetime, time)):
        text = value.isoformat()
    else:
        text = str(value)
    return " ".join(text.replace("\t", " ").splitlines()).strip()


def _check_archive(data: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        if not members or len(members) > MAX_MEMBERS:
            raise ValueError("unsafe archive member count")
        if len({member.filename for member in members}) != len(members):
            raise ValueError("duplicate archive member")
        total = 0
        for member in members:
            if member.flag_bits & 0x1 or member.file_size > MAX_MEMBER_BYTES:
                raise ValueError("unsafe archive member")
            total += member.file_size
            if total > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("archive expands beyond limit")


def _docx(data: bytes) -> str:
    from docx import Document

    document = Document(io.BytesIO(data))
    lines: list[str] = []
    for number, paragraph in enumerate(document.paragraphs, 1):
        text = _clean(paragraph.text)
        if text:
            lines.append(f"Paragraph {number}\t{text}")
    for table_number, table in enumerate(document.tables, 1):
        for row_number, row in enumerate(table.rows, 1):
            values = [_clean(cell.text) for cell in row.cells]
            if any(values):
                lines.append(f"Table {table_number} Row {row_number}\t" + "\t".join(values))
    return "\n".join(lines)


def _xlsx(data: bytes) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(
        io.BytesIO(data), read_only=True, data_only=False, keep_links=False, rich_text=False
    )
    lines: list[str] = []
    try:
        for worksheet in workbook.worksheets:
            sheet = _clean(worksheet.title)
            for row in worksheet.iter_rows():
                for cell in row:
                    if cell.value is not None:
                        lines.append(f"{sheet}!{cell.coordinate}\t{_clean(cell.value)}")
    finally:
        workbook.close()
    return "\n".join(lines)


def _pptx(data: bytes) -> str:
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(data))
    lines: list[str] = []
    for slide_number, slide in enumerate(presentation.slides, 1):
        for shape_number, shape in enumerate(slide.shapes, 1):
            if getattr(shape, "has_table", False):
                table: Any = shape.table
                for row_number, row in enumerate(table.rows, 1):
                    values = [_clean(cell.text) for cell in row.cells]
                    if any(values):
                        lines.append(
                            f"Slide {slide_number} Table {shape_number} Row {row_number}\t"
                            + "\t".join(values)
                        )
            elif getattr(shape, "has_text_frame", False):
                text = _clean(shape.text)
                if text:
                    lines.append(f"Slide {slide_number} Shape {shape_number}\t{text}")
    return "\n".join(lines)


def main() -> None:
    try:
        suffix = sys.argv[1] if len(sys.argv) == 2 else ""
        extractors = {".docx": _docx, ".xlsx": _xlsx, ".pptx": _pptx}
        if suffix not in extractors:
            raise ValueError("unsupported Office format")
        data = sys.stdin.buffer.read(10 * 1024 * 1024 + 1)
        if len(data) > 10 * 1024 * 1024:
            raise ValueError("input too large")
        _check_archive(data)
        text = extractors[suffix](data)
        print(json.dumps({"text": text}, ensure_ascii=False))
    except (ImportError, OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        print(json.dumps({"error": "PARSE_FAILED"}))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
