"""Shared retrieval/answer service: evidence boundaries, citations and bounded context."""

from __future__ import annotations

import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.index import Snapshot, build_index
from enterprise_rag.jobs import IngestionJobManager
from enterprise_rag.providers import Embedder, FakeEmbedder, FakeGenerator, Generator, Reranker
from enterprise_rag.schemas import (
    Answer,
    Chunk,
    Citation,
    Document,
    IndexManifest,
    IngestionJob,
    QueryRequest,
)
from enterprise_rag.terminology import Terminology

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
        reranker: Reranker | None = None,
    ) -> None:
        if settings.mode == "online" and (embedder is None or generator is None):
            raise RagError(
                "NETWORK_DISABLED", "Online mode requires separately verified adapters", 403
            )
        self.settings = settings
        self.embedder = embedder or FakeEmbedder(settings.dimension)
        self.generator = generator or FakeGenerator()
        self.reranker = reranker
        self.terminology = Terminology.load(settings)
        self.snapshot = Snapshot.load(settings, self.embedder)
        self.lock = threading.Lock()
        self._job_manager: IngestionJobManager | None = None
        self._job_manager_lock = threading.Lock()

    def documents(self) -> list[Document]:
        return self.snapshot.documents.copy() if self.snapshot else []

    def _activate_build(self, input_dir: Path) -> IndexManifest:
        manifest = build_index(input_dir, self.settings, self.embedder, self.snapshot)
        self.snapshot = Snapshot.load(self.settings, self.embedder)
        return manifest

    def build(self, input_dir: Path) -> IndexManifest:
        if not self.lock.acquire(blocking=False):
            raise RagError("BUSY", "Knowledge base is busy", 429)
        try:
            return self._activate_build(input_dir)
        finally:
            self.lock.release()

    def _validate_uploads(
        self, uploads: list[tuple[str, bytes]], allow_empty: bool = False
    ) -> None:
        if (not allow_empty and not uploads) or len(uploads) > self.settings.max_files:
            raise RagError("LIMIT_EXCEEDED", "Choose 1 to 100 documents")
        if sum(len(data) for _, data in uploads) > self.settings.max_total_bytes:
            raise RagError("LIMIT_EXCEEDED", "Uploaded corpus exceeds byte limits")
        names: set[str] = set()
        for name, data in uploads:
            if (
                Path(name).name != name
                or "\\" in name
                or name in names
                or Path(name).suffix.lower()
                not in {".txt", ".md", ".pdf", ".docx", ".xlsx", ".pptx"}
                or any(ord(c) < 32 for c in name)
                or len(name) > 200
            ):
                raise RagError(
                    "INVALID_INPUT", "Upload names must be unique safe document filenames"
                )
            if len(data) > self.settings.max_file_bytes:
                raise RagError("LIMIT_EXCEEDED", "Uploaded document exceeds byte limits")
            names.add(name)

    @staticmethod
    def _validate_delete_names(delete_names: list[str]) -> None:
        if (
            len(delete_names) > 100
            or len(delete_names) != len(set(delete_names))
            or any(
                Path(name).name != name
                or "\\" in name
                or len(name) > 200
                or any(ord(character) < 32 for character in name)
                for name in delete_names
            )
        ):
            raise RagError("INVALID_INPUT", "Delete names must be unique safe filenames")

    def upload_and_build(self, uploads: list[tuple[str, bytes]]) -> IndexManifest:
        self._validate_uploads(uploads)
        folder = safe_path(
            self.settings.workspace / "var" / "uploads" / uuid.uuid4().hex,
            self.settings.workspace / "var",
        )
        folder.mkdir(parents=True)
        try:
            for name, data in uploads:
                (folder / name).write_bytes(data)
            return self.build(folder)
        finally:
            if folder.exists():
                shutil.rmtree(folder)

    def update_documents(
        self,
        uploads: list[tuple[str, bytes]],
        delete_names: list[str],
    ) -> IndexManifest:
        self._validate_uploads(uploads, allow_empty=True)
        if not uploads and not delete_names:
            raise RagError("INVALID_INPUT", "Choose documents to add, replace or delete")
        self._validate_delete_names(delete_names)
        upload_names = {name for name, _ in uploads}
        if upload_names.intersection(delete_names):
            raise RagError("INVALID_INPUT", "A document cannot be replaced and deleted together")
        folder = safe_path(
            self.settings.workspace / "var" / "mutations" / uuid.uuid4().hex,
            self.settings.workspace / "var",
        )
        if not self.lock.acquire(blocking=False):
            raise RagError("BUSY", "Knowledge base is busy", 429)
        try:
            snapshot = self.snapshot
            if snapshot is None:
                raise RagError("INDEX_NOT_READY", "Build a knowledge base before updating", 503)
            if snapshot.source_dir is None:
                raise RagError(
                    "INCREMENTAL_UNAVAILABLE",
                    "Rebuild this legacy index once before incremental updates",
                    409,
                )
            current_names = set(snapshot.manifest.source_files)
            missing = set(delete_names).difference(current_names)
            if missing:
                raise RagError(
                    "DOCUMENT_NOT_FOUND", "A document selected for deletion was not found", 404
                )
            folder.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(snapshot.source_dir, folder)
            for name in delete_names:
                (folder / name).unlink()
            for name, data in uploads:
                (folder / name).write_bytes(data)
            if not any(folder.iterdir()):
                raise RagError(
                    "INVALID_INPUT", "A knowledge base must contain at least one document"
                )
            return self._activate_build(folder)
        finally:
            if folder.exists():
                shutil.rmtree(folder)
            self.lock.release()

    def _jobs(self) -> IngestionJobManager:
        with self._job_manager_lock:
            if self._job_manager is None:
                self._job_manager = IngestionJobManager(self)
            return self._job_manager

    def submit_build(self, uploads: list[tuple[str, bytes]]) -> IngestionJob:
        self._validate_uploads(uploads)
        return self._jobs().submit("build", uploads, [])

    def submit_update(
        self, uploads: list[tuple[str, bytes]], delete_names: list[str]
    ) -> IngestionJob:
        self._validate_uploads(uploads, allow_empty=True)
        self._validate_delete_names(delete_names)
        if not uploads and not delete_names:
            raise RagError("INVALID_INPUT", "Choose documents to add, replace or delete")
        return self._jobs().submit("update", uploads, delete_names)

    def ingestion_job(self, job_id: str) -> IngestionJob:
        return self._jobs().get(job_id)

    def ingestion_jobs(self) -> list[IngestionJob]:
        return self._jobs().all_jobs()

    def close(self) -> None:
        with self._job_manager_lock:
            if self._job_manager is not None:
                self._job_manager.close()
                self._job_manager = None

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
        source_names = set(request.filters.source_names)
        media_types = set(request.filters.media_types)
        document_ids = {
            document.document_id
            for document in snapshot.documents
            if (not source_names or source_names.intersection(document.aliases))
            and (not media_types or document.media_type in media_types)
        }
        candidate_count = (
            max(request.top_k, self.settings.rerank_candidates) if self.reranker else request.top_k
        )
        retrieval_question = self.terminology.expand(request.question)
        hits = snapshot.search(
            retrieval_question,
            self.embedder,
            candidate_count,
            request.strategy,
            self.settings.threshold,
            deadline,
            document_ids=document_ids,
        )
        if self.reranker and hits:
            candidates = [snapshot.by_id[hit.chunk_id] for hit in hits]
            ranked_ids = self.reranker.rerank(request.question, candidates, deadline)
            if len(ranked_ids) != len(hits) or set(ranked_ids) != {hit.chunk_id for hit in hits}:
                raise RagError("INVALID_MODEL_OUTPUT", "Reranker changed the candidate set", 502)
            by_id = {hit.chunk_id: hit for hit in hits}
            hits = [
                by_id[chunk_id].model_copy(update={"rank": rank})
                for rank, chunk_id in enumerate(ranked_ids, 1)
            ]
            hits = hits[: request.top_k]
        retrieval_done = time.monotonic()
        evidence: list[Chunk] = []
        evidence_ids: set[str] = set()
        context_chars = 0
        warnings = (
            ["OFFLINE_SIMULATION: hash features and evidence excerpts; not semantic AI"]
            if self.settings.mode == "offline"
            else []
        )
        if retrieval_question != request.question:
            warnings.append("Terminology expansion was applied for retrieval")
        for hit in hits:
            for chunk in snapshot.parent_context(hit.chunk_id, self.settings.parent_context_chunks):
                if chunk.chunk_id in evidence_ids:
                    continue
                if INJECTION.search(chunk.text):
                    warnings.append("Suspicious instruction-like evidence was excluded")
                    continue
                if context_chars + len(chunk.text) <= 4000:
                    evidence.append(chunk)
                    evidence_ids.add(chunk.chunk_id)
                    context_chars += len(chunk.text)
        if evidence and self.settings.evidence_min_query_coverage > 0:
            coverage = self.terminology.coverage(
                request.question, "\n".join(chunk.text for chunk in evidence)
            )
            if coverage < self.settings.evidence_min_query_coverage:
                evidence.clear()
                warnings.append("Evidence query-token coverage was below the configured threshold")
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
