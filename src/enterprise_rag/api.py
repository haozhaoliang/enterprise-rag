"""Loopback-only API; load the immutable snapshot once during lifespan startup."""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from enterprise_rag.config import RagError, Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.runtime import create_knowledge_base, settings_from_environment
from enterprise_rag.schemas import Answer, IngestionJob, QueryRequest


class BodyLimit:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        messages: list[Message] = []
        total = 0
        while True:
            message = await receive()
            messages.append(message)
            total += len(message.get("body", b""))
            if total > 16 * 1024:
                response = error_response("BODY_TOO_LARGE", "Request body exceeds 16 KiB", 413)
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


def error_response(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": uuid.uuid4().hex}},
        status_code=status,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or settings_from_environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.knowledge_base = create_knowledge_base(config)
        try:
            yield
        finally:
            app.state.knowledge_base.close()

    app = FastAPI(title="Enterprise RAG", version="0.1.0", lifespan=lifespan)
    app.add_middleware(BodyLimit)

    @app.exception_handler(RagError)
    async def domain_error(request: Request, exc: RagError) -> JSONResponse:
        return error_response(exc.code, exc.message, exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response("INVALID_INPUT", "Request does not match the input contract", 422)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response("HTTP_ERROR", "Request could not be processed", exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        return error_response("INTERNAL_ERROR", "An internal error occurred", 500)

    @app.get("/health")
    def health(request: Request) -> dict[str, object]:
        kb: KnowledgeBase = request.app.state.knowledge_base
        return {"status": "ok", "mode": config.mode, "index_ready": kb.snapshot is not None}

    @app.get("/v1/documents")
    def documents(request: Request) -> dict[str, object]:
        kb: KnowledgeBase = request.app.state.knowledge_base
        return {"documents": [doc.model_dump() for doc in kb.documents()]}

    @app.get("/v1/ingestion-jobs", response_model=list[IngestionJob])
    def ingestion_jobs(request: Request) -> list[IngestionJob]:
        kb: KnowledgeBase = request.app.state.knowledge_base
        return kb.ingestion_jobs()

    @app.get("/v1/ingestion-jobs/{job_id}", response_model=IngestionJob)
    def ingestion_job(job_id: str, request: Request) -> IngestionJob:
        kb: KnowledgeBase = request.app.state.knowledge_base
        return kb.ingestion_job(job_id)

    @app.post("/v1/query", response_model=Answer)
    def query(body: QueryRequest, request: Request) -> Answer:
        kb: KnowledgeBase = request.app.state.knowledge_base
        return kb.query(body)

    return app
