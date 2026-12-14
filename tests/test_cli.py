import json
import sys
from pathlib import Path

import pytest

from enterprise_rag.cli import main


def test_cli_incremental_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "alpha.txt").write_text("Alpha policy is retained for one year.")
    (initial / "beta.txt").write_text("Beta policy requires approval.")
    monkeypatch.setattr(sys, "argv", ["enterprise-rag", "build", "--input-dir", str(initial)])
    assert main() == 0
    capsys.readouterr()

    changes = tmp_path / "changes"
    changes.mkdir()
    (changes / "alpha.txt").write_text("Alpha policy is retained for two years.")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "enterprise-rag",
            "update",
            "--input-dir",
            str(changes),
            "--delete",
            "beta.txt",
        ],
    )
    assert main() == 0
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["enterprise-rag", "list"])
    assert main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["documents"]) == 1
    assert payload["documents"][0]["source_name"] == "alpha.txt"
