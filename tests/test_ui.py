from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_upload_build_question_and_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = Path(__file__).parents[1] / "src/enterprise_rag/ui.py"
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ui), default_timeout=30).run()
    assert not app.exception
    app.file_uploader[0].upload(
        "equipment.txt", b"Equipment return deadline is seven days.", "text/plain"
    ).run()
    next(button for button in app.button if button.label == "Build from uploads").click().run()
    assert not app.exception
    assert app.metric[0].value == "Ready"
    next(button for button in app.button if button.label == "Find answer").click().run()
    assert not app.exception
    assert any("seven days" in text.value for text in app.text)
    assert any("Lines 1" in caption.value for caption in app.caption)
    assert app.session_state["answer"].mode == "offline"
