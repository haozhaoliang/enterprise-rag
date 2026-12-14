import json
import time
from pathlib import Path
from unittest.mock import patch

from enterprise_rag.config import RagError, Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.schemas import IngestionJob


def wait_for_terminal(service: KnowledgeBase, job_id: str) -> IngestionJob:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = service.ingestion_job(job_id)
        if job.status in {"succeeded", "failed"}:
            return job
        time.sleep(0.01)
    raise AssertionError("ingestion job did not finish")


def test_background_build_persists_sanitized_status(tmp_path: Path) -> None:
    service = KnowledgeBase(Settings(workspace=tmp_path))
    job = service.submit_build([("policy.txt", b"Retention period is seven years.")])
    completed = wait_for_terminal(service, job.job_id)
    assert completed.status == "succeeded"
    assert completed.attempts == 1
    assert service.snapshot
    assert completed.result_index_id == service.snapshot.manifest.index_id
    directory = tmp_path / "var" / "jobs" / job.job_id
    metadata = (directory / "job.json").read_text()
    assert "Retention period" not in metadata
    assert not (directory / "payload").exists()
    assert not (directory / "deletes.json").exists()
    service.close()


def test_background_job_retries_only_bounded_transient_errors(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path, job_retry_delay=0)
    service = KnowledgeBase(settings)
    original = service.upload_and_build
    calls = 0

    def flaky(uploads: list[tuple[str, bytes]]) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RagError("BUSY", "synthetic contention", 429)
        return original(uploads)

    with patch.object(service, "upload_and_build", side_effect=flaky):
        job = service.submit_build([("policy.txt", b"Travel approval is required.")])
        completed = wait_for_terminal(service, job.job_id)
    assert completed.status == "succeeded"
    assert completed.attempts == 2 and calls == 2

    failed = service.submit_build([("broken.pdf", b"not a pdf")])
    completed_failure = wait_for_terminal(service, failed.job_id)
    assert completed_failure.status == "failed"
    assert completed_failure.attempts == 1
    assert completed_failure.error_code == "PARSE_FAILED"
    service.close()


def test_restart_marks_unfinished_job_interrupted(tmp_path: Path) -> None:
    job_id = "a" * 32
    directory = tmp_path / "var" / "jobs" / job_id
    (directory / "payload").mkdir(parents=True)
    (directory / "payload" / "policy.txt").write_text("synthetic")
    now = "2026-12-15T00:00:00+00:00"
    queued = IngestionJob(
        job_id=job_id,
        operation="build",
        status="running",
        created_at=now,
        updated_at=now,
        attempts=1,
        max_attempts=2,
        upload_count=1,
        delete_count=0,
    )
    (directory / "job.json").write_text(queued.model_dump_json())
    (directory / "deletes.json").write_text(json.dumps([]))

    service = KnowledgeBase(Settings(workspace=tmp_path))
    recovered = service.ingestion_job(job_id)
    assert recovered.status == "failed"
    assert recovered.error_code == "INTERRUPTED"
    assert not (directory / "payload").exists()
    service.close()
