"""Single-worker ingestion queue with bounded retries and sanitized persistent status."""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.schemas import IndexManifest, IngestionJob

RETRYABLE = {"BUSY", "OCR_TIMEOUT", "PARSE_TIMEOUT", "UPSTREAM_ERROR", "UPSTREAM_TIMEOUT"}


class JobTarget(Protocol):
    settings: Settings

    def upload_and_build(self, uploads: list[tuple[str, bytes]]) -> IndexManifest: ...

    def update_documents(
        self, uploads: list[tuple[str, bytes]], delete_names: list[str]
    ) -> IndexManifest: ...


class IngestionJobManager:
    def __init__(self, target: JobTarget) -> None:
        self.target = target
        self.root = safe_path(
            target.settings.workspace / "var" / "jobs", target.settings.workspace / "var"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, IngestionJob] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        self._load_history()
        self._worker = threading.Thread(
            target=self._run, name="enterprise-rag-ingestion", daemon=True
        )
        self._worker.start()

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def _job_dir(self, job_id: str) -> Path:
        return safe_path(self.root / job_id, self.root)

    def _write(self, job: IngestionJob) -> None:
        directory = self._job_dir(job.job_id)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / (".job-" + uuid.uuid4().hex)
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(job.model_dump_json())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, directory / "job.json")

    def _load_history(self) -> None:
        for directory in sorted(self.root.iterdir(), key=lambda path: path.name):
            if not directory.is_dir() or not directory.name.isalnum():
                continue
            metadata = directory / "job.json"
            try:
                if metadata.stat().st_size > 16 * 1024:
                    continue
                job = IngestionJob.model_validate_json(metadata.read_text())
            except (OSError, ValueError):
                continue
            if job.status in {"queued", "running"}:
                job = job.model_copy(
                    update={
                        "status": "failed",
                        "updated_at": self._now(),
                        "error_code": "INTERRUPTED",
                    }
                )
                self._write(job)
                self._cleanup_payload(job.job_id)
            self._jobs[job.job_id] = job

    def submit(
        self,
        operation: Literal["build", "update"],
        uploads: list[tuple[str, bytes]],
        delete_names: list[str],
    ) -> IngestionJob:
        if operation not in {"build", "update"}:
            raise RagError("INVALID_INPUT", "Unsupported ingestion operation")
        with self._lock:
            pending = sum(job.status in {"queued", "running"} for job in self._jobs.values())
            if pending >= self.target.settings.max_pending_jobs:
                raise RagError("BUSY", "Too many ingestion jobs are pending", 429)
            now = self._now()
            job = IngestionJob(
                job_id=uuid.uuid4().hex,
                operation=operation,
                status="queued",
                created_at=now,
                updated_at=now,
                attempts=0,
                max_attempts=self.target.settings.job_max_attempts,
                upload_count=len(uploads),
                delete_count=len(delete_names),
            )
            directory = self._job_dir(job.job_id)
            payload = directory / "payload"
            payload.mkdir(parents=True)
            for name, data in uploads:
                (payload / name).write_bytes(data)
            (directory / "deletes.json").write_text(
                json.dumps(delete_names, ensure_ascii=False), encoding="utf-8"
            )
            self._write(job)
            self._jobs[job.job_id] = job
        self._queue.put(job.job_id)
        return job

    def get(self, job_id: str) -> IngestionJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise RagError("JOB_NOT_FOUND", "Ingestion job was not found", 404)
            return job.model_copy()

    def all_jobs(self) -> list[IngestionJob]:
        with self._lock:
            return sorted(
                (job.model_copy() for job in self._jobs.values()),
                key=lambda job: (job.created_at, job.job_id),
                reverse=True,
            )[:100]

    def _update(self, job: IngestionJob, **changes: object) -> IngestionJob:
        updated = job.model_copy(update={**changes, "updated_at": self._now()})
        with self._lock:
            self._jobs[job.job_id] = updated
            self._write(updated)
        return updated

    def _payload(self, job: IngestionJob) -> tuple[list[tuple[str, bytes]], list[str]]:
        directory = self._job_dir(job.job_id)
        payload = safe_path(directory / "payload", directory)
        uploads = [
            (path.name, path.read_bytes())
            for path in sorted(payload.iterdir(), key=lambda item: item.name)
            if path.is_file() and not path.is_symlink()
        ]
        deletes = json.loads((directory / "deletes.json").read_text())
        if not isinstance(deletes, list) or not all(isinstance(name, str) for name in deletes):
            raise RagError("INVALID_INPUT", "Invalid queued deletion list")
        return uploads, [name for name in deletes if isinstance(name, str)]

    def _cleanup_payload(self, job_id: str) -> None:
        directory = self._job_dir(job_id)
        payload = directory / "payload"
        if payload.exists():
            shutil.rmtree(payload)
        deletes = directory / "deletes.json"
        if deletes.exists():
            deletes.unlink()

    def _run(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get()
            if job_id is None:
                return
            try:
                job = self.get(job_id)
                for attempt in range(1, job.max_attempts + 1):
                    job = self._update(job, status="running", attempts=attempt, error_code=None)
                    try:
                        uploads, deletes = self._payload(job)
                        result = (
                            self.target.upload_and_build(uploads)
                            if job.operation == "build"
                            else self.target.update_documents(uploads, deletes)
                        )
                    except RagError as exc:
                        if exc.code in RETRYABLE and attempt < job.max_attempts:
                            if self._stop.wait(self.target.settings.job_retry_delay * attempt):
                                return
                            continue
                        self._update(job, status="failed", error_code=exc.code)
                        break
                    except (OSError, ValueError, json.JSONDecodeError):
                        self._update(job, status="failed", error_code="INTERNAL_ERROR")
                        break
                    except Exception:
                        self._update(job, status="failed", error_code="INTERNAL_ERROR")
                        break
                    else:
                        self._update(
                            job,
                            status="succeeded",
                            result_index_id=result.index_id,
                            error_code=None,
                        )
                        break
                self._cleanup_payload(job_id)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._worker.join(timeout=2)
