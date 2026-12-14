"""Validated domain contracts and stable, content-derived identifiers."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Strategy = Literal["dense", "bm25", "hybrid"]
MediaType = Literal[
    "text/plain",
    "text/markdown",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(value: object) -> str:
    return digest(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    )


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class TextUnit(Contract):
    unit_id: Digest
    document_id: Digest
    text: str = Field(max_length=200_000)
    page_number: int | None = Field(default=None, ge=1)


class Document(Contract):
    document_id: Digest
    source_name: str = Field(min_length=1, max_length=200)
    aliases: list[str] = Field(default_factory=list)
    media_type: MediaType
    content_sha256: Digest
    parser_version: str = "text-v1"
    pages: int = Field(ge=1, le=100)
    warnings: list[str] = Field(default_factory=list)


class Chunk(Contract):
    chunk_id: Digest
    document_id: Digest
    unit_id: Digest
    text: str = Field(min_length=1, max_length=2000)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    page_number: int | None = Field(default=None, ge=1)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def positions(self) -> Self:
        if self.char_end - self.char_start != len(self.text) or not self.text.strip():
            raise ValueError("Invalid character span")
        if self.page_number is None:
            if self.line_start is None or self.line_end is None or self.line_end < self.line_start:
                raise ValueError("Text chunks require a valid line span")
        elif self.line_start is not None or self.line_end is not None:
            raise ValueError("PDF chunks use physical page numbers")
        return self


class IndexManifest(Contract):
    schema_version: Literal[1, 2] = 2
    index_id: Digest
    created_at: str
    provider: str
    model: str
    endpoint: str = "offline"
    dimension: int = Field(ge=1, le=4096)
    normalization: Literal["l2"] = "l2"
    chunk_size: int = Field(ge=100, le=2000)
    overlap: int = Field(ge=0)
    document_count: int = Field(ge=1, le=100)
    chunk_count: int = Field(ge=1, le=5000)
    row_ids: list[Digest]
    files: dict[str, Digest]
    source_files: dict[str, Digest] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("Invalid overlap")
        if len(self.row_ids) != self.chunk_count or len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("Invalid row mapping")
        data = self.model_dump(exclude={"index_id", "created_at"})
        if self.schema_version == 1:
            if self.source_files:
                raise ValueError("Legacy manifests cannot contain source files")
            data.pop("source_files")
        elif not 1 <= len(self.source_files) <= 100:
            raise ValueError("Invalid source file mapping")
        if self.index_id != stable_id(data):
            raise ValueError("Invalid manifest digest")
        return self


class SearchHit(Contract):
    chunk_id: Digest
    score: float = Field(allow_inf_nan=False)
    rank: int = Field(ge=1)
    strategy: Strategy
    score_kind: Literal["cosine", "bm25", "rrf"]


class Citation(Contract):
    document_id: Digest
    source_name: str
    chunk_id: Digest
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    quote: str = Field(max_length=400)
    truncated: bool = False


class Generated(Contract):
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(max_length=2000)
    citation_ids: list[Digest] = Field(max_length=5)


class Answer(Contract):
    request_id: str
    index_id: Digest
    mode: Literal["offline", "online"]
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Citation]
    hits: list[SearchHit]
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float]
    usage: dict[str, int] | None = None


class IngestionJob(Contract):
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    operation: Literal["build", "update"]
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: str
    updated_at: str
    attempts: int = Field(ge=0, le=3)
    max_attempts: int = Field(ge=1, le=3)
    upload_count: int = Field(ge=0, le=100)
    delete_count: int = Field(ge=0, le=100)
    result_index_id: Digest | None = None
    error_code: str | None = Field(default=None, pattern=r"^[A-Z_]{1,64}$")


class QueryFilters(Contract):
    source_names: list[str] = Field(default_factory=list, max_length=20)
    media_types: list[MediaType] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def valid_values(self) -> Self:
        if any(not name.strip() for name in self.source_names):
            raise ValueError("Source names cannot be blank")
        if len(set(self.source_names)) != len(self.source_names) or len(
            set(self.media_types)
        ) != len(self.media_types):
            raise ValueError("Filter values must be unique")
        return self


class QueryRequest(Contract):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=5)
    strategy: Strategy = "dense"
    filters: QueryFilters = Field(default_factory=QueryFilters)

    @model_validator(mode="after")
    def nonblank(self) -> Self:
        if not self.question.strip():
            raise ValueError("Question cannot be blank")
        return self
