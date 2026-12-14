import json
from pathlib import Path

import pytest

from enterprise_rag.config import RagError, Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.schemas import QueryRequest
from enterprise_rag.terminology import Terminology


def test_builtin_terminology_expands_retrieval_and_coverage(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path)
    terminology = Terminology.load(settings)
    assert "equipment return deadline" in terminology.variants("equipment handback deadline")
    assert (
        terminology.coverage(
            "equipment handback deadline", "Equipment return deadline is seven days."
        )
        == 1.0
    )

    service = KnowledgeBase(settings)
    service.upload_and_build(
        [("equipment.txt", b"Equipment return deadline is seven calendar days.")]
    )
    answer = service.query(QueryRequest(question="equipment handback deadline", strategy="hybrid"))
    assert answer.status == "answered"
    assert answer.citations[0].source_name == "equipment.txt"
    assert any("Terminology expansion" in warning for warning in answer.warnings)


def test_custom_terminology_is_bounded_and_workspace_local(tmp_path: Path) -> None:
    glossary = tmp_path / "terminology.json"
    glossary.write_text(json.dumps({"asset surrender": ["equipment return"]}))
    settings = Settings(workspace=tmp_path, terminology_path=Path("terminology.json"))
    terminology = Terminology.load(settings)
    assert terminology.expand("asset surrender deadline").endswith("equipment return deadline")

    glossary.write_text("[]")
    with pytest.raises(RagError) as invalid:
        Terminology.load(settings)
    assert invalid.value.code == "INVALID_CONFIG"

    outside = tmp_path.parent / "outside-terminology.json"
    outside.write_text(json.dumps({"a": ["b"]}))
    with pytest.raises(RagError):
        Terminology.load(settings.model_copy(update={"terminology_path": outside}))
