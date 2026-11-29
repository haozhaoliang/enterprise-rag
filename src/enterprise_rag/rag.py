"""Shared retrieval/answer service: evidence boundaries, citations and bounded context."""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path

from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.index import Snapshot, build_index
from enterprise_rag.providers import Embedder, FakeEmbedder, FakeGenerator, Generator
from enterprise_rag.schemas import Answer, Chunk, Citation, Document, IndexManifest, QueryRequest

INJECTION = re.compile(
    r"ignore.{0,50}(?:instruction|system|previous)|忽略.{0,30}(?:指令|规则)|"
    r"(?:reveal|print|send).{0,30}(?:secret|api.key|password)|"
    r"(?:泄露|输出|发送).{0,20}(?:密钥|密码)|<\|?(?:system|assistant)|"
    r"(?:change|override).{0,30}(?:endpoint|budget)|调用工具",
    re.IGNORECASE | re.DOTALL,
)


class KnowledgeBase:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
    ) -> None:
        if settings.mode == "online" and (embedder is None or generator is None):
            raise RagError(
                "NETWORK_DISABLED", "Online mode requires separately verified adapters", 403
            )
        self.settings = settings
        self.embedder = embedder or FakeEmbedder(settings.dimension)
        self.generator = generator or FakeGenerator()
        self.snapshot = Snapshot.load(settings, self.embedder)
        self.lock = threading.Lock()

    def documents(self) -> list[Document]:
        return self.snapshot.documents.copy() if self.snapshot else []

    def build(self, input_dir: Path) -> IndexManifest:
        if not self.lock.acquire(blocking=False):
            raise RagError("BUSY", "Knowledge base is busy", 429)
        try:
            manifest = build_index(input_dir, self.settings, self.embedder)
            self.snapshot = Snapshot.load(self.settings, self.embedder)
            return manifest
        finally:
            self.lock.release()

    def upload_and_build(self, uploads: list[tuple[str, bytes]]) -> IndexManifest:
        if not 1 <= len(uploads) <= self.settings.max_files:
            raise RagError("LIMIT_EXCEEDED", "Choose 1 to 100 documents")
        if sum(len(data) for _, data in uploads) > self.settings.max_total_bytes:
            raise RagError("LIMIT_EXCEEDED", "Uploaded corpus exceeds byte limits")
        names: set[str] = set()
        for name, data in uploads:
            if (
                Path(name).name != name
                or "\\" in name
                or name in names
                or Path(name).suffix.lower() not in {".txt", ".md", ".pdf"}
                or any(ord(c) < 32 for c in name)
                or len(name) > 200
            ):
                raise RagError(
                    "INVALID_INPUT", "Upload names must be unique safe document filenames"
                )
            if len(data) > self.settings.max_file_bytes:
                raise RagError("LIMIT_EXCEEDED", "Uploaded document exceeds byte limits")
            names.add(name)
        folder = safe_path(
            self.settings.workspace / "var" / "uploads" / uuid.uuid4().hex,
            self.settings.workspace / "var",
        )
        folder.mkdir(parents=True)
        for name, data in uploads:
            (folder / name).write_bytes(data)
        return self.build(folder)

    def query(self, request: QueryRequest) -> Answer:
        if not self.lock.acquire(blocking=False):
            raise RagError("BUSY", "Knowledge base is busy", 429)
        try:
            return self._query(request)
        finally:
            self.lock.release()

    def _query(self, request: QueryRequest) -> Answer:
        started = time.monotonic()
        deadline = started + 60
        snapshot = self.snapshot
        if snapshot is None:
            raise RagError("INDEX_NOT_READY", "Build a knowledge base before querying", 503)
        hits = snapshot.search(
            request.question,
            self.embedder,
            request.top_k,
            request.strategy,
            self.settings.threshold,
            deadline,
        )
        retrieval_done = time.monotonic()
        evidence: list[Chunk] = []
        context_chars = 0
        warnings = (
            ["OFFLINE_SIMULATION: hash features and evidence excerpts; not semantic AI"]
            if self.settings.mode == "offline"
            else []
        )
        for hit in hits:
            chunk = snapshot.by_id[hit.chunk_id]
            if INJECTION.search(chunk.text):
                warnings.append("Suspicious instruction-like evidence was excluded")
                continue
            if context_chars + len(chunk.text) <= 4000:
                evidence.append(chunk)
                context_chars += len(chunk.text)
        citations: list[Citation] = []
        status = "insufficient_evidence"
        answer_text = "Insufficient evidence in this knowledge base."
        if evidence:
            generated = self.generator.generate(request.question, evidence, deadline)
            allowed = {chunk.chunk_id: chunk for chunk in evidence}
            citation_ids = generated.citation_ids
            if (
                len(set(citation_ids)) != len(citation_ids)
                or any(cid not in allowed for cid in citation_ids)
                or (
                    generated.status == "answered"
                    and (not citation_ids or not generated.answer.strip())
                )
                or (generated.status == "insufficient_evidence" and citation_ids)
            ):
                raise RagError(
                    "INVALID_MODEL_OUTPUT", "Answer citations did not match supplied evidence", 502
                )
            if generated.status == "answered":
                status, answer_text = "answered", generated.answer
                for cid in citation_ids:
                    chunk = allowed[cid]
                    citations.append(
                        Citation(
                            document_id=chunk.document_id,
                            chunk_id=cid,
                            source_name=snapshot.documents_by_id[chunk.document_id].source_name,
                            page_number=chunk.page_number,
                            line_start=chunk.line_start,
                            line_end=chunk.line_end,
                            quote=chunk.text[:400],
                            truncated=len(chunk.text) > 400,
                        )
                    )
        if time.monotonic() > deadline:
            raise RagError("UPSTREAM_TIMEOUT", "Query deadline exceeded", 504)
        return Answer.model_validate(
            {
                "request_id": uuid.uuid4().hex,
                "index_id": snapshot.manifest.index_id,
                "mode": self.settings.mode,
                "status": status,
                "answer": answer_text,
                "citations": [c.model_dump() for c in citations],
                "hits": [h.model_dump() for h in hits],
                "warnings": list(dict.fromkeys(warnings)),
                "timings_ms": {
                    "retrieval": round((retrieval_done - started) * 1000, 3),
                    "total": round((time.monotonic() - started) * 1000, 3),
                },
                "usage": None,
            }
        )
