"""Immutable FAISS snapshots with verified metadata and deterministic retrieval."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Plus

from enterprise_rag.chunking import split_units
from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.parsing import ingest
from enterprise_rag.providers import Embedder, normalize_vectors
from enterprise_rag.schemas import (
    Chunk,
    Contract,
    Document,
    IndexManifest,
    SearchHit,
    Strategy,
    TextUnit,
    digest,
    stable_id,
)
from enterprise_rag.tokenization import tokenize

FILES = {"documents.json", "units.json", "chunks.json", "index.faiss"}


def build_index(input_dir: Path, settings: Settings, embedder: Embedder) -> IndexManifest:
    root = settings.index_path()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = safe_path(root / ".writer.lock", root)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RagError("BUSY", "Another process is building this index", 429) from exc
        try:
            return _build_index(input_dir, settings, embedder)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _build_index(input_dir: Path, settings: Settings, embedder: Embedder) -> IndexManifest:
    documents, units = ingest(input_dir, settings)
    chunks = split_units(units, settings)
    arrays = [
        normalize_vectors(
            embedder.embed([c.text for c in chunks[i : i + 10]]),
            len(chunks[i : i + 10]),
            embedder.dimension,
        )
        for i in range(0, len(chunks), 10)
    ]
    vectors = np.concatenate(arrays)
    index = faiss.IndexFlatIP(embedder.dimension)
    index.add(vectors)
    root = settings.index_path()
    root.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    staging = root / (".staging-" + name)
    destination = root / name
    staging.mkdir()
    try:
        records: list[tuple[str, Sequence[Contract]]] = [
            ("documents.json", documents),
            ("units.json", units),
            ("chunks.json", chunks),
        ]
        for filename, models in records:
            (staging / filename).write_text(
                json.dumps([model.model_dump() for model in models], ensure_ascii=False),
                encoding="utf-8",
            )
        faiss.write_index(index, str(staging / "index.faiss"))
        data = {
            "schema_version": 1,
            "provider": embedder.provider,
            "model": embedder.model,
            "endpoint": embedder.endpoint,
            "dimension": embedder.dimension,
            "normalization": "l2",
            "chunk_size": settings.chunk_size,
            "overlap": settings.overlap,
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "row_ids": [c.chunk_id for c in chunks],
            "files": {file: digest((staging / file).read_bytes()) for file in sorted(FILES)},
        }
        manifest = IndexManifest.model_validate(
            {**data, "index_id": stable_id(data), "created_at": datetime.now(UTC).isoformat()}
        )
        (staging / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        Snapshot.from_directory(staging, settings, embedder)
        staging.rename(destination)
        pointer = root / (".current-" + name)
        with pointer.open("w", encoding="utf-8") as handle:
            handle.write(name)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pointer, root / "CURRENT")
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


class Snapshot:
    def __init__(
        self,
        manifest: IndexManifest,
        documents: list[Document],
        units: list[TextUnit],
        chunks: list[Chunk],
        index: faiss.IndexFlatIP,
    ) -> None:
        self.manifest, self.documents, self.units, self.chunks, self.index = (
            manifest,
            documents,
            units,
            chunks,
            index,
        )
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.documents_by_id = {doc.document_id: doc for doc in documents}
        self.tokens = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Plus([tokens or ["<empty>"] for tokens in self.tokens])

    @classmethod
    def load(cls, settings: Settings, embedder: Embedder) -> Snapshot | None:
        root = settings.index_path()
        pointer = safe_path(root / "CURRENT", root)
        if not pointer.exists():
            return None
        if pointer.stat().st_size > 64:
            raise RagError("INDEX_MISMATCH", "Invalid active snapshot", 503)
        name = pointer.read_text()
        if not re.fullmatch(r"[a-f0-9]{32}", name):
            raise RagError("INDEX_MISMATCH", "Invalid active snapshot", 503)
        return cls.from_directory(safe_path(root / name, root), settings, embedder)

    @classmethod
    def from_directory(cls, path: Path, settings: Settings, embedder: Embedder) -> Snapshot:
        try:
            manifest_path = safe_path(path / "manifest.json", path)
            if manifest_path.stat().st_size > 2_000_000:
                raise ValueError("Manifest too large")
            manifest = IndexManifest.model_validate_json(manifest_path.read_text())
            if (manifest.provider, manifest.model, manifest.endpoint, manifest.dimension) != (
                embedder.provider,
                embedder.model,
                embedder.endpoint,
                embedder.dimension,
            ):
                raise ValueError("Embedding configuration mismatch")
            if set(manifest.files) != FILES:
                raise ValueError("Unexpected snapshot files")
            blobs: dict[str, bytes] = {}
            for name, expected in manifest.files.items():
                file = safe_path(path / name, path)
                if file.stat().st_size > 100 * 1024 * 1024:
                    raise ValueError("Snapshot file too large")
                blobs[name] = file.read_bytes()
                if digest(blobs[name]) != expected:
                    raise ValueError("Snapshot checksum mismatch")
            documents = [Document.model_validate(d) for d in json.loads(blobs["documents.json"])]
            units = [TextUnit.model_validate(u) for u in json.loads(blobs["units.json"])]
            chunks = [Chunk.model_validate(c) for c in json.loads(blobs["chunks.json"])]
            if len(documents) != manifest.document_count or len(
                {d.document_id for d in documents}
            ) != len(documents):
                raise ValueError("Document count mismatch")
            ids = {d.document_id for d in documents}
            if any(u.document_id not in ids for u in units) or len(
                {u.unit_id for u in units}
            ) != len(units):
                raise ValueError("Invalid text units")
            for doc in documents:
                doc_units = [u for u in units if u.document_id == doc.document_id]
                if (
                    len(doc_units) != doc.pages
                    or stable_id([u.text for u in doc_units]) != doc.content_sha256
                ):
                    raise ValueError("Document content mismatch")
                if doc.media_type == "application/pdf" and [
                    u.page_number for u in doc_units
                ] != list(range(1, doc.pages + 1)):
                    raise ValueError("Physical pages mismatch")
            config = settings.model_copy(
                update={"chunk_size": manifest.chunk_size, "overlap": manifest.overlap}
            )
            if (
                split_units(units, config) != chunks
                or [c.chunk_id for c in chunks] != manifest.row_ids
            ):
                raise ValueError("Chunk mapping mismatch")
            index = faiss.deserialize_index(
                np.frombuffer(blobs["index.faiss"], dtype=np.uint8).copy()
            )
            if (
                not isinstance(index, faiss.IndexFlatIP)
                or index.d != manifest.dimension
                or index.ntotal != len(chunks)
            ):
                raise ValueError("Index type/count/dimension mismatch")
            vectors = index.reconstruct_n(0, index.ntotal)
            if not np.isfinite(vectors).all() or not np.allclose(
                np.linalg.norm(vectors, axis=1), 1, atol=1e-5
            ):
                raise ValueError("Invalid indexed vectors")
            return cls(manifest, documents, units, chunks, index)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, RagError) as exc:
            raise RagError("INDEX_MISMATCH", "Snapshot integrity validation failed", 503) from exc

    def search(
        self,
        question: str,
        embedder: Embedder,
        top_k: int,
        strategy: Strategy,
        threshold: float,
        deadline: float | None = None,
    ) -> list[SearchHit]:
        if not 1 <= top_k <= 5:
            raise RagError("INVALID_INPUT", "top_k must be between 1 and 5")
        dense: list[tuple[str, float]] = []
        lexical: list[tuple[str, float]] = []
        if strategy in ("dense", "hybrid"):
            query = normalize_vectors(
                embedder.embed([question], deadline), 1, self.manifest.dimension
            )
            scores, rows = self.index.search(query, self.index.ntotal)
            dense = sorted(
                [
                    (self.chunks[int(row)].chunk_id, float(score))
                    for score, row in zip(scores[0], rows[0], strict=True)
                    if 0 <= row < len(self.chunks) and score >= threshold
                ],
                key=lambda x: (-x[1], x[0]),
            )
        if strategy in ("bm25", "hybrid"):
            tokens = tokenize(question)
            scores = self.bm25.get_scores(tokens)
            lexical = sorted(
                [
                    (chunk.chunk_id, float(score))
                    for chunk, words, score in zip(self.chunks, self.tokens, scores, strict=True)
                    if set(tokens).intersection(words) and score > 0
                ],
                key=lambda x: (-x[1], x[0]),
            )
        if strategy == "hybrid":
            fused: dict[str, float] = {}
            for ranking in (dense, lexical):
                for rank, (chunk_id, _) in enumerate(ranking, 1):
                    fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (60 + rank)
            selected = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
        else:
            selected = dense if strategy == "dense" else lexical
        kind = {"dense": "cosine", "bm25": "bm25", "hybrid": "rrf"}[strategy]
        return [
            SearchHit.model_validate(
                {
                    "chunk_id": cid,
                    "score": score,
                    "rank": rank,
                    "strategy": strategy,
                    "score_kind": kind,
                }
            )
            for rank, (cid, score) in enumerate(selected[:top_k], 1)
        ]
