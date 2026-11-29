# Architecture

The MVP is a single-process domain service with three entry points. It does not need a
vector database server, agent framework or GPU.

```mermaid
flowchart TD
    CLI[CLI build / list / query] --> KB[KnowledgeBase service]
    API[FastAPI read-only API] --> KB
    UI[Streamlit upload / build / query] --> KB
    KB --> Parse[Path checks + UTF-8 / isolated pypdf parser]
    Parse --> Chunk[Page-local windows + stable IDs]
    Chunk --> Embed[Embedder interface]
    Embed --> Flat[Normalized FAISS IndexFlatIP]
    Flat --> Disk[Checksummed snapshot + atomic CURRENT pointer]
    Disk --> Load[Startup integrity validation]
    Load --> Memory[In-memory snapshot]
    Memory --> Dense[Dense search]
    Memory --> Lexical[BM25Plus]
    Dense --> RRF[Optional reciprocal rank fusion]
    Lexical --> RRF
    RRF --> Context[Bounded untrusted evidence]
    Context --> Generate[Generator interface]
    Generate --> Cite[Citation validation and source locations]
```

| Module | Responsibility |
|---|---|
| `schemas.py`, `config.py` | Strict data contracts, explicit settings, safe paths and classified errors |
| `parsing.py`, `pdf_worker.py` | Bounded ingestion, content deduplication, PDF physical pages |
| `chunking.py` | Exact character spans, overlap and stable chunk identity |
| `tokenization.py`, `providers.py` | Deterministic lexical features; fake and mock-only HTTP provider contracts |
| `index.py` | Normalization, FlatIP, snapshot validation, BM25Plus and RRF |
| `rag.py` | Shared build/query service, concurrency guard, context and citation checks |
| `cli.py`, `api.py`, `ui.py` | Thin delivery interfaces |

## Index consistency

A snapshot contains documents, text units, chunks, FAISS vectors and a manifest. SHA-256
binds every payload; the manifest also binds the ordered chunk IDs, model, endpoint, dimension
and chunking parameters. Loading validates metadata, recomputes chunk spans/IDs, verifies
physical page sequences and inspects the index type, vector count, dimensions and normalization.
Checksums detect corruption; they are not signatures against a malicious local writer.

A successful build writes a new directory and atomically replaces the active pointer. Failed
builds preserve the prior snapshot. A file lock rejects concurrent writers. Existing readers
remain on their in-memory version: there is no automatic cross-process hot reload.

All FlatIP candidates are sorted by descending raw score and ascending chunk ID before Top-K
truncation. This resolves exact ties across the cutoff. Near-equal floats are not rounded into
ties. BM25Plus uses word/character-bigram tokens and excludes documents with zero token overlap.
Hybrid retrieval fuses eligible rankings using `sum(1 / (60 + rank))`; the dense threshold is
applied to cosine candidates, not to BM25 or RRF values.

## Trust boundaries

Input paths must stay inside the workspace and cannot traverse symlinks. Runtime outputs stay
under `var/`. PDF extraction runs in a short-lived subprocess with a deadline; it is not a
complete sandbox for adversarial PDFs. Use trusted inputs only.

Evidence cannot select endpoints, change network mode, authorize calls or create tools. The
mock chat request separates trusted instructions from JSON-encoded evidence. A limited pattern
screen excludes obvious instruction-like chunks; both false negatives and false positives are
possible. Citations must refer to actual supplied evidence. UI excerpts use text rendering.

The default path never loads credentials. Live HTTP transport is disabled. Service entitlement
is separate for chat, embeddings and future reranking. A real integration still needs account,
region, data, token-budget and currency-budget review; mock success is not live verification.
