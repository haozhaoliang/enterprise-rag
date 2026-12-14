# Quick start

Use Intel macOS 15+ and an existing Python 3.11.15 interpreter. From the repository root:

```sh
uv sync --locked --extra api --extra ui --extra office --group dev --no-python-downloads
uv run --offline --no-sync enterprise-rag build --input-dir examples/documents
uv run --offline --no-sync enterprise-rag update --input-dir path/to/changed-files --delete old-policy.pdf
uv run --offline --no-sync enterprise-rag list
uv run --offline --no-sync enterprise-rag query --question "hotel allowance nightly limit" --strategy hybrid
uv run --offline --no-sync streamlit run src/enterprise_rag/ui.py
```

At `http://127.0.0.1:8501`, load the samples or upload trusted TXT, MD, text-layer PDF, DOCX,
XLSX or PPTX files. Office formulas are extracted as text and are never executed.
Build the knowledge base, choose a retrieval strategy, and inspect the source cards beside the
answer. The hotel question demonstrates a physical page-2 citation. Offline mode is a simulation.
Background build/update buttons return immediately; rerun the page to refresh queued, running,
succeeded or failed status. A task retries transient failures at most twice by default.

A build replaces the corpus. The `update` command and matching UI actions add, replace or delete
named source files while reusing unchanged chunk vectors. Directory ingestion accepts files
directly inside the specified input directory; nested directories and unsupported files are
rejected. Input paths must remain inside the project. Runtime snapshots and uploads are stored
only under ignored `var/`.

For the API, build first, then run:

```sh
uv run --offline --no-sync uvicorn enterprise_rag.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/documents
curl -X POST http://127.0.0.1:8000/v1/query -H 'Content-Type: application/json' -d '{"question":"equipment return deadline","strategy":"hybrid","top_k":3}'
```

Restart the API after rebuilding in another process. A missing index returns `index_ready=false`
and query status 503; a corrupt existing snapshot prevents startup. Do not expose this
unauthenticated demo to the public internet.

## Troubleshooting

- **No extractable text:** install the `ocr` extra, Poppler and Tesseract language data, then set
  `ENTERPRISE_RAG_OCR_BACKEND=tesseract`; otherwise use a PDF with a text layer or TXT/MD.
- **Snapshot integrity error:** retain the failed artifact for diagnosis, then build a new trusted
  corpus with the CLI. The application never fetches or repairs external indexes automatically.
- **Empty retrieval:** try the exact policy terminology or BM25/hybrid. Hash embeddings are lexical,
  not semantic; a correct refusal is preferable to invented evidence.
- **Unsupported platform:** the current uv lock targets Darwin x86_64 only; do not assume an ARM or
  Linux installation has been verified.
- **UI automation timeout under a system sandbox:** PyArrow may be unable to inspect CPU metadata.
  Run the authorized local UI test in a normal desktop environment; keep the test network guard.

No `.env` file is required or automatically loaded. The template documents separate future
service settings. To opt in, export the variables documented in `.env.example` and set
`ENTERPRISE_RAG_MODE=online`; the application never loads that file automatically.
