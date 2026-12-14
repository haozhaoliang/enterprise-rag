# Validation record

Latest validation updated on 2026-12-15 using Intel macOS, Python 3.11.15 and uv.
All fixtures are synthetic. No real model API was called and no model was downloaded.

| Check | Actual result |
|---|---|
| `python -m pytest -q` | 88 passed, 1 dependency deprecation warning, 8.30 seconds |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 48 files already formatted at the final code check |
| `mypy` | No issues in 34 source files; strict mode |
| Streamlit upload/build/query AppTest | Passed, including answer excerpt and line citation |
| Live local HTTP smoke | Health, document list and query all HTTP 200; PDF physical page 2 verified |
| Real Chrome interaction | Seven synthetic files uploaded and indexed; hotel-policy answer and page-2 source displayed |
| Offline synthetic evaluation | 29 questions; BM25/hybrid Hit@1 25/25; citation 25/25; refusal 4/4 |

Tests cover content deduplication, stable IDs, chunk spans, physical pages including blank pages,
encrypted/invalid PDFs, parser timeout, file/path limits, vector validation, exact Top-K ties,
snapshot corruption, writer contention, startup loading, query reuse, citations, refusal,
injection patterns, heading-aware parent context, pre-retrieval metadata filters, verified source
snapshots, incremental add/replace/delete with vector reuse, API validation, upload UI, optional OCR wiring,
background ingestion status, bounded retry and interrupted-job recovery,
bounded DOCX/XLSX/PPTX parsing with stable textual coordinates, explicit online runtime
configuration, mock-provider retry/timeout behavior and Jina rerank response validation.
A separate process also imports application modules with socket access blocked.

The warning is Starlette's deprecation of HTTPX-backed TestClient in favor of HTTPX2. The current
locked combination passes its tests; no additional HTTP client was added solely to suppress
that warning. The native FAISS package has no usable type stubs, so its import is the narrow
exception to missing-import checks. `rank_bm25` and `openpyxl` are also untyped third-party
packages.

The first UI AppTest inside a restricted system sandbox timed out while PyArrow emitted CPU
metadata permission errors. The isolated UI test passed under normal local permissions, then
the full network-guarded suite passed. This is a reported environment limitation, not a skipped test.

The recorded benchmark is a purpose-written **synthetic offline regression**, not an independent
test of semantic retrieval or generation. Scores are not probabilities. The initial BM25/hybrid
out-of-scope refusal result (1/4) motivated a deterministic 40% evidence-coverage gate; the final
recorded result is 4/4 with answerable retrieval and citation unchanged. No production performance,
customer deployment, real-model accuracy, full prompt-injection robustness or cross-platform
compatibility is claimed. Authorized live-model evaluation remains future work.

The two README screenshots were captured from the running local Streamlit application and
visually reviewed. They contain only synthetic document content, public UI labels and measured
request timing; they do not include personal paths, credentials or unrelated browser content.
