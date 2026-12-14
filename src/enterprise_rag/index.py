"""Immutable FAISS snapshots with verified metadata and deterministic retrieval."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import uuid
from bisect import bisect_right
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


def build_index(
    input_dir: Path,
    settings: Settings,
    embedder: Embedder,
    previous: Snapshot | None = None,
) -> IndexManifest:
    root = settings.index_path()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = safe_path(root / ".writer.lock", root)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RagError("BUSY", "Another process is building this index", 429) from exc
        try:
            return _build_index(input_dir, settings, embedder, previous)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _build_index(
    input_dir: Path,
    settings: Settings,
    embedder: Embedder,
    previous: Snapshot | None,
) -> IndexManifest:
    documents, units = ingest(input_dir, settings)
    chunks = split_units(units, settings)
    vectors = np.empty((len(chunks), embedder.dimension), dtype=np.float32)
    previous_rows = (
        {chunk_id: row for row, chunk_id in enumerate(previous.manifest.row_ids)}
        if previous
        else {}
    )
    missing: list[int] = []
    for row, chunk in enumerate(chunks):
        old_row = previous_rows.get(chunk.chunk_id)
        if previous is not None and old_row is not None:
            vectors[row] = previous.index.reconstruct(old_row)
        else:
            missing.append(row)
    for offset in range(0, len(missing), 10):
        rows = missing[offset : offset + 10]
        embedded = normalize_vectors(
            embedder.embed([chunks[row].text for row in rows]),
            len(rows),
            embedder.dimension,
        )
        vectors[rows] = embedded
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
        source_dir = staging / "sources"
        source_dir.mkdir()
        source_files: dict[str, str] = {}
        source_root = safe_path(input_dir, settings.workspace)
        for source in sorted(source_root.iterdir(), key=lambda path: path.name):
            raw = source.read_bytes()
            (source_dir / source.name).write_bytes(raw)
            source_files[source.name] = digest(raw)
        faiss.write_index(index, str(staging / "index.faiss"))
        data = {
            "schema_version": 2,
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
            "source_files": source_files,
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
        source_dir: Path | None,
    ) -> None:
        self.manifest, self.documents, self.units, self.chunks, self.index = (
            manifest,
            documents,
            units,
            chunks,
            index,
        )
        self.source_dir = source_dir
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.documents_by_id = {doc.document_id: doc for doc in documents}
        self.units_by_id = {unit.unit_id: unit for unit in units}
        self.tokens = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Plus([tokens or ["<empty>"] for tokens in self.tokens])
        self.parent_groups = self._build_parent_groups()

    def _build_parent_groups(self) -> dict[str, tuple[str, ...]]:
        chunks_by_unit: dict[str, list[Chunk]] = {}
        for chunk in self.chunks:
            chunks_by_unit.setdefault(chunk.unit_id, []).append(chunk)
        groups: dict[str, tuple[str, ...]] = {}
        for unit_id, unit_chunks in chunks_by_unit.items():
            ordered = sorted(unit_chunks, key=lambda chunk: (chunk.char_start, chunk.chunk_id))
            unit = self.units_by_id[unit_id]
            document = self.documents_by_id[unit.document_id]
            grouped: dict[int, list[Chunk]] = {}
            if document.media_type == "text/markdown":
                starts = [
                    match.start() for match in re.finditer(r"(?m)^#{1,6}[ \t]+\S.*$", unit.text)
                ]
                for chunk in ordered:
                    section = max(0, bisect_right(starts, chunk.char_start))
                    grouped.setdefault(section, []).append(chunk)
            else:
                for position, chunk in enumerate(ordered):
                    grouped.setdefault(position // 3, []).append(chunk)
            for members in grouped.values():
                member_ids = tuple(chunk.chunk_id for chunk in members)
                for chunk in members:
                    groups[chunk.chunk_id] = member_ids
        return groups

    def parent_context(self, chunk_id: str, limit: int) -> list[Chunk]:
        anchor = self.by_id[chunk_id]
        group = self.parent_groups.get(chunk_id, (chunk_id,))
        unit = self.units_by_id[anchor.unit_id]
        document = self.documents_by_id[unit.document_id]
        preferred = (
            self.by_id[group[0]]
            if document.media_type == "text/markdown" and group[0] != chunk_id
            else None
        )
        excluded = {chunk_id, preferred.chunk_id if preferred else chunk_id}
        related = [self.by_id[related_id] for related_id in group if related_id not in excluded]
        related.sort(
            key=lambda chunk: (
                abs(chunk.char_start - anchor.char_start),
                chunk.char_start,
                chunk.chunk_id,
            )
        )
        selected = [anchor, *([preferred] if preferred else [])]
        selected.extend(related[: max(0, limit - len(selected))])
        return sorted(selected, key=lambda chunk: (chunk.char_start, chunk.chunk_id))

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
            source_dir: Path | None = None
            if manifest.schema_version == 2:
                source_dir = safe_path(path / "sources", path)
                if not source_dir.is_dir():
                    raise ValueError("Missing source directory")
                source_paths = sorted(source_dir.iterdir(), key=lambda source: source.name)
                if {source.name for source in source_paths} != set(manifest.source_files):
                    raise ValueError("Source file mapping mismatch")
                total_source_bytes = 0
                for source in source_paths:
                    if (
                        not source.is_file()
                        or source.is_symlink()
                        or source.name != Path(source.name).name
                    ):
                        raise ValueError("Invalid source file")
                    source_size = source.stat().st_size
                    total_source_bytes += source_size
                    if (
                        source_size > settings.max_file_bytes
                        or total_source_bytes > settings.max_total_bytes
                    ):
                        raise ValueError("Source files exceed size limits")
                    raw = source.read_bytes()
                    if digest(raw) != manifest.source_files[source.name]:
                        raise ValueError("Source file checksum mismatch")
                aliases = {alias for document in documents for alias in document.aliases}
                if aliases != set(manifest.source_files) or any(
                    source_digest not in ids for source_digest in manifest.source_files.values()
                ):
                    raise ValueError("Source files do not match documents")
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
            return cls(manifest, documents, units, chunks, index, source_dir)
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
        document_ids: set[str] | None = None,
    ) -> list[SearchHit]:
        if not 1 <= top_k <= 50:
            raise RagError("INVALID_INPUT", "retrieval top_k must be between 1 and 50")
        if document_ids == set():
            return []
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
                    if 0 <= row < len(self.chunks)
                    and score >= threshold
                    and (document_ids is None or self.chunks[int(row)].document_id in document_ids)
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
                    if set(tokens).intersection(words)
                    and score > 0
                    and (document_ids is None or chunk.document_id in document_ids)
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
