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
| `jobs.py` | Single-worker ingestion queue, sanitized status persistence and bounded retries |
| `cli.py`, `api.py`, `ui.py` | Thin delivery interfaces |

## Index consistency

A version-2 snapshot contains verified source files, documents, text units, chunks, FAISS vectors
and a manifest. SHA-256
binds every payload; the manifest also binds the ordered chunk IDs, model, endpoint, dimension
and chunking parameters. Loading validates metadata, recomputes chunk spans/IDs, verifies
physical page sequences and inspects the index type, vector count, dimensions and normalization.
Checksums detect corruption; they are not signatures against a malicious local writer.

A successful build writes a new directory and atomically replaces the active pointer. Failed
builds preserve the prior snapshot. A file lock rejects concurrent writers. Existing readers
remain on their in-memory version: there is no automatic cross-process hot reload.

Document add, replace and delete operations create a new immutable source/index snapshot. Chunk
IDs that still exist reuse their prior normalized vectors; only new or changed chunks are sent to
the configured embedder. A failed mutation leaves the prior pointer and in-memory snapshot active.
Version-1 snapshots remain queryable but require one full rebuild before incremental mutation.

Background ingestion uses one daemon worker per active application service, so index writes remain
serialized. Job metadata records only operation, counts, timestamps, attempts, result index ID and
error code. Uploaded payloads are removed after terminal success/failure. Transient contention and
timeout/upstream errors retry at most the configured attempt limit; validation and parsing failures
do not retry. On restart, unfinished local jobs become `failed/INTERRUPTED` rather than being
silently replayed. This local queue is a P0 deployment mechanism, not a substitute for the durable
distributed queue planned for P1.

All FlatIP candidates are sorted by descending raw score and ascending chunk ID before Top-K
truncation. This resolves exact ties across the cutoff. Near-equal floats are not rounded into
ties. BM25Plus uses word/character-bigram tokens and excludes documents with zero token overlap.
Hybrid retrieval fuses eligible rankings using `sum(1 / (60 + rank))`; the dense threshold is
applied to cosine candidates, not to BM25 or RRF values.

Stable child chunks remain the retrieval and reranking unit. After ranking, the service expands
each hit with a bounded parent window. Markdown parents follow ATX heading sections; other formats
use deterministic groups of three adjacent child chunks. Markdown expansion prioritizes the
section-heading chunk. Expansion never changes the ranked hit list or bypasses evidence injection
checks.

A bounded JSON terminology dictionary produces deterministic equivalent query variants before
retrieval. Expansion is limited to 20 variants and 4,000 combined characters; it does not alter the
question sent to the generator. Evidence coverage evaluates the best original/equivalent variant.
Custom dictionaries must stay inside the workspace and pass size, term and alias limits.

## Trust boundaries

Input paths must stay inside the workspace and cannot traverse symlinks. Runtime outputs stay
under `var/`. PDF extraction runs in a short-lived subprocess with a deadline; it is not a
complete sandbox for adversarial PDFs. Use trusted inputs only.

Evidence cannot select endpoints, change network mode, authorize calls or create tools. The
mock chat request separates trusted instructions from JSON-encoded evidence. A limited pattern
screen excludes obvious instruction-like chunks; both false negatives and false positives are
possible. Before generation, a configurable gate requires a minimum fraction of normalized query
tokens to occur in the selected evidence. Weak-overlap hits remain visible for diagnosis but do
not reach the generator. The gate can be lowered or disabled only after semantic-provider
evaluation. Citations must refer to actual supplied evidence. UI excerpts use text rendering.

The default path never loads credentials and stays offline. Live HTTP transport is an explicit
`ENTERPRISE_RAG_MODE=online` opt-in. Service entitlement is separate for chat, embeddings and
reranking. A real deployment still needs account, region, data, token-budget and currency-budget
review; contract-test success is not production verification.
