import io
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from enterprise_rag.config import RagError, Settings
from enterprise_rag.parsing import parse_bytes


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(workspace=tmp_path, chunk_size=100, overlap=20)


def test_docx_text_and_table_coordinates(settings: Settings) -> None:
    from docx import Document

    document = Document()
    document.add_paragraph("Remote work requires manager approval.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Owner"
    table.cell(0, 1).text = "People Operations"
    output = io.BytesIO()
    document.save(output)

    parsed, units = parse_bytes("policy.docx", output.getvalue(), settings)
    assert parsed.parser_version == "office-v1"
    assert parsed.media_type.endswith("wordprocessingml.document")
    assert units[0].page_number is None
    assert "Paragraph 1\tRemote work requires manager approval." in units[0].text
    assert "Table 1 Row 1\tOwner\tPeople Operations" in units[0].text


def test_xlsx_cell_coordinates_and_formula_text(settings: Settings) -> None:
    from openpyxl import Workbook

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Budget"
    worksheet["A1"] = "Department"
    worksheet["B2"] = "=SUM(1,2)"
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()

    parsed, units = parse_bytes("budget.xlsx", output.getvalue(), settings)
    assert parsed.media_type.endswith("spreadsheetml.sheet")
    assert "Budget!A1\tDepartment" in units[0].text
    assert "Budget!B2\t=SUM(1,2)" in units[0].text


def test_pptx_slide_and_shape_coordinates(settings: Settings) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text = "Quarterly risk review"
    output = io.BytesIO()
    presentation.save(output)

    parsed, units = parse_bytes("review.pptx", output.getvalue(), settings)
    assert parsed.media_type.endswith("presentationml.presentation")
    assert "Slide 1 Shape 1\tQuarterly risk review" in units[0].text


def test_office_signature_timeout_and_worker_failure(settings: Settings) -> None:
    with pytest.raises(RagError, match="signature"):
        parse_bytes("bad.docx", b"not a zip", settings)
    with patch(
        "enterprise_rag.parsing.subprocess.run",
        side_effect=subprocess.TimeoutExpired("office", 1),
    ):
        with pytest.raises(RagError) as timeout:
            parse_bytes("slow.xlsx", b"PK-synthetic", settings)
    assert timeout.value.code == "PARSE_TIMEOUT"

    failed = subprocess.CompletedProcess([], 2, b'{"error":"PARSE_FAILED"}', b"")
    with patch("enterprise_rag.parsing.subprocess.run", return_value=failed):
        with pytest.raises(RagError) as failure:
            parse_bytes("broken.pptx", b"PK-synthetic", settings)
    assert failure.value.code == "PARSE_FAILED"
