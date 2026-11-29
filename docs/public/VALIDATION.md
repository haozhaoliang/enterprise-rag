# Validation record

Validated on 2026-11-30 using Intel macOS 15.8.3, Python 3.11.15 and uv 0.13.5.
All fixtures are synthetic. No real model API was called and no model was downloaded.

| Check | Actual result |
|---|---|
| `python -m pytest -q` | 61 passed, 1 dependency deprecation warning, 12.82 seconds |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 29 files already formatted at the final code check |
| `mypy` | No issues in 23 source files; strict mode |
| Streamlit upload/build/query AppTest | Passed, including answer excerpt and line citation |
| Live local HTTP smoke | Health, document list and query all HTTP 200; PDF physical page 2 verified |
| Real Chrome interaction | Seven synthetic files uploaded and indexed; hotel-policy answer and page-2 source displayed |
| Tiny lexical comparison | Dense 6/9, BM25 9/9, hybrid 9/9 answerable source hit@5 |

Tests cover content deduplication, stable IDs, chunk spans, physical pages including blank pages,
encrypted/invalid PDFs, parser timeout, file/path limits, vector validation, exact Top-K ties,
snapshot corruption, writer contention, startup loading, query reuse, citations, refusal,
injection patterns, API validation, upload UI and mock-provider retry/timeout behavior.
A separate process also imports application modules with socket access blocked.

The warning is Starlette's deprecation of HTTPX-backed TestClient in favor of HTTPX2. The current
locked combination passes its tests; no additional HTTP client was added solely to suppress
that warning. The native FAISS package has no usable type stubs, so its import is the narrow
exception to missing-import checks. `rank_bm25` is also an untyped third-party package.

The first UI AppTest inside a restricted system sandbox timed out while PyArrow emitted CPU
metadata permission errors. The isolated UI test passed under normal local permissions, then
the full network-guarded suite passed. This is a reported environment limitation, not a skipped test.

The recorded benchmark is a small purpose-written **lexical smoke**, not an independent test
of semantic retrieval or generation. Scores are not probabilities. No production performance,
customer deployment, real-model accuracy, full prompt-injection robustness or cross-platform
compatibility is claimed. Real model evaluation and the larger planned dataset remain future work.

The two README screenshots were captured from the running local Streamlit application and
visually reviewed. They contain only synthetic document content, public UI labels and measured
request timing; they do not include personal paths, credentials or unrelated browser content.
