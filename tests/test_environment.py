"""Synthetic compatibility checks, not application behavior or quality evaluation."""

import importlib
import socket
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

from enterprise_rag.config import RagError
from enterprise_rag.runtime import settings_from_environment


@pytest.mark.parametrize(
    "module",
    ["enterprise_rag", "numpy", "faiss", "pypdf", "pydantic", "fastapi", "uvicorn", "httpx"],
)
def test_dependency_import(module: str) -> None:
    assert importlib.import_module(module) is not None


def test_isolated_python_311() -> None:
    assert sys.version_info[:2] == (3, 11)
    assert sys.prefix != sys.base_prefix
    assert Path(sys.prefix).resolve() == Path(__file__).resolve().parents[1] / ".venv"


def test_network_guard() -> None:
    with pytest.raises(RuntimeError, match="Network access is disabled"):
        socket.getaddrinfo("example.invalid", 443)
    with socket.socket() as client:
        with pytest.raises(RuntimeError, match="Network access is disabled"):
            client.connect(("127.0.0.1", 9))


def test_runtime_defaults_offline_and_online_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTERPRISE_RAG_MODE", raising=False)
    monkeypatch.delenv("ENTERPRISE_RAG_EVIDENCE_MIN_QUERY_COVERAGE", raising=False)
    defaults = settings_from_environment()
    assert defaults.mode == "offline"
    assert defaults.evidence_min_query_coverage == 0.40
    monkeypatch.setenv("ENTERPRISE_RAG_EVIDENCE_MIN_QUERY_COVERAGE", "0.25")
    assert settings_from_environment().evidence_min_query_coverage == 0.25
    monkeypatch.setenv("ENTERPRISE_RAG_MODE", "online")
    with pytest.raises(RagError, match="ENTERPRISE_RAG_EMBEDDING_ENDPOINT"):
        settings_from_environment()


def test_online_runtime_configuration_redacts_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = {
        "ENTERPRISE_RAG_MODE": "online",
        "ENTERPRISE_RAG_REGION": "cn-beijing",
        "ENTERPRISE_RAG_API_KEY": "synthetic-secret",
        "ENTERPRISE_RAG_EMBEDDING_ENDPOINT": (
            "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
        ),
        "ENTERPRISE_RAG_EMBEDDING_MODEL": "text-embedding-v4",
        "ENTERPRISE_RAG_CHAT_ENDPOINT": (
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        ),
        "ENTERPRISE_RAG_CHAT_MODEL": "qwen-plus",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    settings = settings_from_environment()
    assert settings.mode == "online"
    assert "synthetic-secret" not in repr(settings)
    assert "api_key" not in settings.model_dump()["embedding"]


def test_faiss_numpy_and_serialization(tmp_path: Path) -> None:
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]], dtype=np.float32)
    query = np.array([[0.8, 0.5, 0.1]], dtype=np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(3)
    index.add(vectors)
    scores, rows = index.search(query, 4)
    expected_scores = query @ vectors.T
    expected_rows = np.argsort(-expected_scores, axis=1)
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_allclose(
        scores, np.take_along_axis(expected_scores, expected_rows, axis=1), atol=1e-6
    )
    index_path = tmp_path / "synthetic.faiss"
    faiss.write_index(index, str(index_path))
    restored = faiss.read_index(str(index_path))
    restored_scores, restored_rows = restored.search(query, 4)
    np.testing.assert_array_equal(restored_rows, rows)
    np.testing.assert_array_equal(restored_scores, scores)
    _, oversized_rows = restored.search(query, 6)
    np.testing.assert_array_equal(oversized_rows[0, 4:], [-1, -1])


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]])
def test_top_k_boundary_ties_require_complete_candidates(order: list[int]) -> None:
    # Three exact ties cross k=2. Sorting only FAISS's k results cannot fix membership.
    ids = ["chunk-c", "chunk-a", "chunk-b", "chunk-d"]
    vectors = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32)[order]
    row_ids = [ids[row] for row in order]
    query = np.array([[1, 0]], dtype=np.float32)
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    scores, rows = index.search(query, index.ntotal)
    candidates = sorted(
        zip(scores[0], rows[0], strict=True), key=lambda item: (-float(item[0]), row_ids[item[1]])
    )
    selected = [row_ids[row] for _, row in candidates[:2]]
    assert selected == ["chunk-a", "chunk-b"]
    np.testing.assert_array_equal(query @ vectors.T, [[1 if row < 3 else 0 for row in order]])
