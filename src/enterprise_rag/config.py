"""Explicit project-local settings; no environment-file or global secret discovery."""

from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator

from enterprise_rag.schemas import Contract


class RagError(Exception):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def safe_path(path: Path, root: Path) -> Path:
    absolute = path.absolute()
    if any(part.is_symlink() for part in [absolute, *absolute.parents]):
        raise RagError("INVALID_INPUT", "Symbolic links are not accepted")
    resolved = absolute.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise RagError("INVALID_INPUT", "Path must remain within the allowed directory")
    return resolved


class ServiceConfig(Contract):
    endpoint: str = ""
    model: str = ""
    region: str = ""
    api_key: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    quota_verified: bool = False

    def validate_access(self, allowed_hosts: set[str] | None = None) -> None:
        url = urlsplit(self.endpoint)
        allowed = allowed_hosts or {
            "dashscope.aliyuncs.com",
            "dashscope-intl.aliyuncs.com",
            "dashscope-us.aliyuncs.com",
        }
        workspace_host = bool(url.hostname and url.hostname.endswith(".maas.aliyuncs.com"))
        if (
            url.scheme != "https"
            or (url.hostname not in allowed and not workspace_host)
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.port not in (None, 443)
        ):
            raise RagError("INVALID_CONFIG", "An approved HTTPS service endpoint is required")
        if not all([self.model, self.region, self.api_key.get_secret_value(), self.quota_verified]):
            raise RagError(
                "AUTHORIZATION_REQUIRED", "Service credentials, region and quota must be verified"
            )


class Settings(Contract):
    workspace: Path = Field(default_factory=Path.cwd)
    index_dir: Path = Path("var/index")
    mode: Literal["offline", "online"] = "offline"
    chunk_size: int = Field(default=800, ge=100, le=2000)
    overlap: int = Field(default=120, ge=0)
    dimension: int = Field(default=1024, ge=64, le=4096)
    threshold: float = Field(default=0.30, ge=-1, le=1)
    evidence_min_query_coverage: float = Field(default=0.40, ge=0, le=1)
    terminology_path: Path | None = None
    rerank_candidates: int = Field(default=20, ge=5, le=20)
    parent_context_chunks: int = Field(default=3, ge=1, le=5)
    job_max_attempts: int = Field(default=2, ge=1, le=3)
    job_retry_delay: float = Field(default=0.2, ge=0, le=5)
    max_pending_jobs: int = Field(default=20, ge=1, le=100)
    max_files: int = Field(default=100, ge=1, le=100)
    max_file_bytes: int = Field(default=10 * 1024 * 1024, ge=1, le=10 * 1024 * 1024)
    max_total_bytes: int = Field(default=50 * 1024 * 1024, ge=1, le=50 * 1024 * 1024)
    max_chars: int = Field(default=2_000_000, ge=1, le=2_000_000)
    max_chunks: int = Field(default=5000, ge=1, le=5000)
    pdf_timeout: float = Field(default=15.0, gt=0, le=15)
    office_timeout: float = Field(default=20.0, gt=0, le=30)
    ocr_backend: Literal["disabled", "tesseract"] = "disabled"
    ocr_language: str = Field(default="eng+chi_sim", pattern=r"^[A-Za-z0-9_+-]{1,64}$")
    ocr_timeout: float = Field(default=60.0, gt=0, le=120)
    chat: ServiceConfig = Field(default_factory=ServiceConfig)
    embedding: ServiceConfig = Field(default_factory=ServiceConfig)
    rerank: ServiceConfig = Field(default_factory=ServiceConfig)

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be less than chunk size")
        return self

    def index_path(self) -> Path:
        path = self.index_dir if self.index_dir.is_absolute() else self.workspace / self.index_dir
        return safe_path(path, self.workspace / "var")
