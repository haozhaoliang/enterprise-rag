"""Explicit runtime wiring for offline mode or opt-in live providers."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import SecretStr

from enterprise_rag.config import RagError, ServiceConfig, Settings
from enterprise_rag.providers import BailianAdapter, JinaReranker
from enterprise_rag.rag import KnowledgeBase


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RagError("AUTHORIZATION_REQUIRED", f"Set {name} for online mode")
    return value


def settings_from_environment(workspace: Path | None = None) -> Settings:
    """Read only ENTERPRISE_RAG_* variables; never load a .env file implicitly."""
    mode = os.environ.get("ENTERPRISE_RAG_MODE", "offline").strip().lower()
    if mode not in {"offline", "online"}:
        raise RagError("INVALID_CONFIG", "ENTERPRISE_RAG_MODE must be offline or online")
    base: dict[str, object] = {
        "workspace": workspace or Path.cwd(),
        "mode": mode,
        "ocr_backend": os.environ.get("ENTERPRISE_RAG_OCR_BACKEND", "disabled"),
        "ocr_language": os.environ.get("ENTERPRISE_RAG_OCR_LANGUAGE", "eng+chi_sim"),
        "evidence_min_query_coverage": float(
            os.environ.get("ENTERPRISE_RAG_EVIDENCE_MIN_QUERY_COVERAGE", "0.40")
        ),
    }
    terminology_path = os.environ.get("ENTERPRISE_RAG_TERMINOLOGY_PATH", "").strip()
    if terminology_path:
        base["terminology_path"] = Path(terminology_path)
    if mode == "online":
        dimension = int(os.environ.get("ENTERPRISE_RAG_EMBEDDING_DIMENSION", "1024"))
        base.update(
            {
                "dimension": dimension,
                "embedding": ServiceConfig(
                    endpoint=_required("ENTERPRISE_RAG_EMBEDDING_ENDPOINT"),
                    model=_required("ENTERPRISE_RAG_EMBEDDING_MODEL"),
                    region=_required("ENTERPRISE_RAG_REGION"),
                    api_key=SecretStr(_required("ENTERPRISE_RAG_API_KEY")),
                    quota_verified=True,
                ),
                "chat": ServiceConfig(
                    endpoint=_required("ENTERPRISE_RAG_CHAT_ENDPOINT"),
                    model=_required("ENTERPRISE_RAG_CHAT_MODEL"),
                    region=_required("ENTERPRISE_RAG_REGION"),
                    api_key=SecretStr(_required("ENTERPRISE_RAG_API_KEY")),
                    quota_verified=True,
                ),
            }
        )
        rerank_key = os.environ.get("ENTERPRISE_RAG_RERANK_API_KEY", "").strip()
        if rerank_key:
            base["rerank"] = ServiceConfig(
                endpoint="https://api.jina.ai/v1/rerank",
                model=os.environ.get(
                    "ENTERPRISE_RAG_RERANK_MODEL", "jina-reranker-v2-base-multilingual"
                ),
                region="global",
                api_key=SecretStr(rerank_key),
                quota_verified=True,
            )
    return Settings.model_validate(base)


def create_knowledge_base(settings: Settings | None = None) -> KnowledgeBase:
    config = settings or settings_from_environment()
    if config.mode == "offline":
        return KnowledgeBase(config)
    adapter = BailianAdapter(
        config.embedding,
        config.chat,
        config.dimension,
        allow_live=True,
    )
    reranker = None
    if config.rerank.api_key.get_secret_value():
        reranker = JinaReranker(config.rerank, allow_live=True)
    return KnowledgeBase(config, embedder=adapter, generator=adapter, reranker=reranker)
