# Enterprise RAG

**A local document knowledge workspace with inspectable retrieval and source citations.**

[中文说明](README_CN.md) · [Quick start](docs/public/QUICKSTART.md) · [Architecture](docs/public/ARCHITECTURE.md)

Find policy information across PDF, Markdown and text documents, compare retrieval
strategies, and trace every answer excerpt to its physical page or text lines. The
project makes ingestion, index integrity and evidence handling visible and testable.

This MVP runs entirely offline on Intel macOS CPU. Its default embeddings are deterministic
lexical hash features and its answers are labelled evidence excerpts. **It does not claim
semantic understanding or LLM answer quality.** Explicit online mode supports live
Bailian-compatible embeddings and chat, with optional Jina reranking. Optional local
Poppler plus Tesseract OCR fills pages that have no extractable text.

## What works

- UTF-8 TXT/Markdown and text-layer PDF ingestion, content deduplication and document listing.
- Fixed overlapping windows with stable IDs, exact character offsets and page/line provenance.
- Normalized FAISS `IndexFlatIP`, BM25Plus and reciprocal rank fusion (RRF).
- English word and Chinese character-bigram tokenization without model downloads.
- Immutable, checksummed snapshots, atomic activation, single-writer locking and startup validation.
- Deterministic Top-K boundary ties; queries reuse the already loaded in-memory snapshot.
- Evidence-bounded answers, citation validation, no-evidence refusal and basic injection screening.
- Shared CLI, FastAPI and Streamlit workflows, including upload, build, query and source inspection.

## Interface

Actual screenshots from the local application using the synthetic demonstration corpus:

![Knowledge workspace](docs/public/screenshots/workspace.png)

![Answer with physical-page citation](docs/public/screenshots/answer.png)

## Architecture

```mermaid
flowchart LR
    D[TXT / Markdown / text PDF] --> P[Bounded parsing and deduplication]
    P --> C[Windows and source locations]
    C --> E[Embedding interface]
    E --> I[FAISS and verified JSON snapshot]
    C --> B[BM25Plus]
    Q[CLI / FastAPI / Streamlit] --> R[Dense / BM25 / RRF retrieval]
    I --> R
    B --> R
    R --> G[Bounded evidence and generator interface]
    G --> V[Citation validation]
    V --> A[Answer or refusal with sources]
```

The API loads and validates the snapshot during startup. Queries do not reread the index.
The Streamlit session replaces its own snapshot only after a successful build. A separately
running API retains its loaded version until restarted.

## Install and run

Validated on **Intel macOS 15.8.3, CPython 3.11.15 and uv 0.13.5**. FAISS's selected wheel
requires macOS 15+. The lock currently targets Darwin x86_64; other platforms are unverified.
Use an existing Python 3.11.15 interpreter:

```sh
uv sync --locked --extra api --extra ui --extra office --group dev --no-python-downloads
uv run --offline --no-sync enterprise-rag build --input-dir examples/documents
uv run --offline --no-sync enterprise-rag update --input-dir path/to/changed-files --delete old-policy.pdf
uv run --offline --no-sync enterprise-rag query --question "equipment return deadline" --strategy hybrid
uv run --offline --no-sync streamlit run src/enterprise_rag/ui.py
```

Open **http://127.0.0.1:8501**. Use “Load sample knowledge base”, or upload TXT, Markdown, PDF,
DOCX, XLSX and PPTX documents and select “Build from uploads”. Use “Add or replace uploads” and
“Delete selected documents” for incremental changes; unchanged chunk vectors are reused.
The sidebar can also queue full or incremental ingestion in the background and shows sanitized
job status with bounded retry attempts.
Choose dense, BM25 or hybrid retrieval, then ask a question.

Run the API in another terminal **after building the index**:

```sh
uv run --offline --no-sync uvicorn enterprise_rag.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Endpoints include `GET /health`, `GET /v1/documents`, `GET /v1/ingestion-jobs`,
`GET /v1/ingestion-jobs/{job_id}` and `POST /v1/query`. Ingestion submission remains local to the
CLI/UI until authentication and authorization are implemented. Example query body:

```json
{"question": "What is the hotel allowance?", "top_k": 3, "strategy": "hybrid"}
```

Input directories must be inside the project workspace; indexes and uploads stay in `var/`.
No API key or `.env` file is needed. Settings are explicit Python objects; environment files
and global credentials are not automatically loaded. Streamlit usage statistics and secrets
file discovery are disabled in the project configuration.

## Demonstration and validation

The original [sample corpus](examples/README.md) contains seven fictional workplace documents,
including a two-page PDF. Example questions: “equipment return deadline”, “设备归还期限”, and
“hotel allowance nightly limit”. The last question should cite physical page 2.

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/python scripts/benchmark_retrieval.py
```

The tests exercise parsing, boundaries, invalid embeddings, source/index snapshot tampering,
incremental vector reuse, deterministic ranking, citations, refusals, API contracts, UI
upload/query and mock provider failures.
Python socket/DNS access is blocked during tests; this is not an OS security sandbox.
Final test counts and platform results are recorded in [validation](docs/public/VALIDATION.md).

The reproducible [offline quality report](benchmarks/OFFLINE_QUALITY.md) evaluates 29 synthetic
questions across retrieval, MRR, citations, refusals, terminology and latency. BM25 and hybrid
retrieve and cite the annotated source for all 25 answerable questions, including four terminology
queries, while refusing all 4 out-of-scope questions.
Fake embeddings and synthetic data make this a regression baseline, not a real-model production
accuracy claim. The earlier
[`lexical_smoke.json`](benchmarks/lexical_smoke.json) remains as a historical baseline.

Before generation, a deterministic evidence gate requires at least 40% of normalized query tokens
to occur in the selected evidence. This blocks weak lexical overlap while keeping retrieval hits
visible for diagnosis. Semantic-heavy deployments can tune
`ENTERPRISE_RAG_EVIDENCE_MIN_QUERY_COVERAGE` or set it to `0` after evaluation.

The built-in bounded terminology dictionary expands common enterprise phrases only for retrieval;
the generator still receives the original user question. Set `ENTERPRISE_RAG_TERMINOLOGY_PATH` to
a workspace-local JSON object such as `{"asset surrender": ["equipment return"]}` to replace the
defaults. Files are limited to 64 KiB, 100 terms and 10 aliases per term.

## Technology

Python 3.11 · Pydantic 2 · NumPy 2 · FAISS CPU · pypdf · python-docx · openpyxl · python-pptx · HTTPX · FastAPI · Streamlit ·
rank-bm25 · uv · pytest · Ruff · mypy. Versions and transitive dependencies are fixed in `uv.lock`.
No orchestration framework, GPU runtime or local language model is required.

## Offline and optional online use

Offline mode uses `FakeEmbedder` and `FakeGenerator`, explicitly labelled in all answer outputs.
The Bailian adapter has separate embedding/chat endpoint, model, region, credential and quota
contracts. It checks input ordering, dimensions, finite values, bounded retries and answer schemas.
Live transport is enabled only when `ENTERPRISE_RAG_MODE=online`; Jina reranking uses its own key.
The application never loads `.env` implicitly. See `.env.example` for the explicit variables.

Real models still require service/region/plan verification, data permission, token/cost controls
and a real evaluation. Never commit credentials or place them directly in source files.

## Limits and next steps

- Single-user loopback demo: no authentication, tenant isolation, public hosting or production SLA.
- At most 100 files, 10 MiB/file, 50 MiB/input, 100 pages/PDF, 2 million extracted characters and
  5,000 chunks. PDF parsing has a 15-second subprocess deadline; inputs must still be trusted.
- Optional Poppler/Tesseract OCR is available for scanned pages; table reconstruction and agent
  tools are not implemented.
- Chinese bigrams are deterministic segmentation, not dictionary-based linguistic word segmentation.
- Injection screening is a limited heuristic and may miss attacks or reject benign discussions.
  Untrusted excerpts are rendered as text; structural citation checks do not prove factual support.
- Scores have different meanings: cosine, BM25 and RRF scores are not interchangeable confidence values.
- Existing readers remain on their snapshot after another process builds a new one. Restart the API
  or reload the browser session to switch versions. Old snapshots/uploads remain local until removed.
- Planned next: provider evaluation, tokenizer comparisons and richer table-aware parsing.

## Attribution and licensing

This project integrates standard RAG techniques using the libraries listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). It does not claim authorship of FAISS, BM25,
PDF parsing engines or other upstream algorithms. Application code and synthetic fixtures were
written for this repository; no external application source or private datasets are vendored.

The application code and original synthetic fixtures are released under the
[MIT License](LICENSE). Third-party dependencies retain their own licenses and copyright notices;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Credentials, runtime data and private working
documents are excluded from Git.
