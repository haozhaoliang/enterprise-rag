from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from enterprise_rag.api import create_app
from enterprise_rag.config import Settings
from enterprise_rag.index import Snapshot
from enterprise_rag.rag import KnowledgeBase


def test_api_lifecycle_validation_and_query(tmp_path: Path) -> None:
    config = Settings(workspace=tmp_path)
    service = KnowledgeBase(config)
    service.upload_and_build([("policy.txt", b"Equipment return deadline is seven days.")])
    with patch.object(Snapshot, "load", wraps=Snapshot.load) as load:
        with TestClient(create_app(config)) as client:
            assert load.call_count == 1
            assert client.get("/health").json()["index_ready"] is True
            assert len(client.get("/v1/documents").json()["documents"]) == 1
            assert client.get("/v1/ingestion-jobs").json() == []
            assert client.get("/v1/ingestion-jobs/missing").status_code == 404
            for _ in range(2):
                response = client.post(
                    "/v1/query", json={"question": "equipment return", "strategy": "hybrid"}
                )
                assert response.status_code == 200
                assert response.json()["citations"][0]["source_name"] == "policy.txt"
            assert load.call_count == 1
            response = client.post(
                "/v1/query",
                json={
                    "question": "equipment return",
                    "filters": {"source_names": ["missing.txt"]},
                },
            )
            assert response.status_code == 200
            assert response.json()["status"] == "insufficient_evidence"
            assert response.json()["hits"] == []
            response = client.post(
                "/v1/query", json={"question": "x", "api_key": "synthetic-secret"}
            )
            assert response.status_code == 422 and "synthetic-secret" not in response.text
            assert client.post("/v1/query", content="x" * 17000).status_code == 413
            assert client.get("/unknown").status_code == 404


def test_empty_api_no_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHAT_API_KEY", "synthetic-not-a-real-key")
    with TestClient(create_app(Settings(workspace=tmp_path))) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "mode": "offline",
            "index_ready": False,
        }
        assert client.post("/v1/query", json={"question": "hello"}).status_code == 503
