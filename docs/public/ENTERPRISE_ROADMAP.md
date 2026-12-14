# Enterprise knowledge base roadmap

The product is a general enterprise knowledge base. It is not tied to an e-commerce domain.

## P0 — useful knowledge workspace

- [x] Deterministic dense, BM25 and RRF retrieval with traceable citations.
- [x] Optional live embeddings, grounded generation, reranking and scanned-PDF OCR.
- [x] Retrieve a broader candidate pool before reranking and return only the requested Top-K.
- [x] Exact document-name and media-type filters enforced before retrieval and reranking.
- [x] Heading-aware parent context expansion over stable child retrieval chunks.
- [x] DOCX, XLSX and PPTX ingestion with stable line-based source coordinates.
- [x] Incremental add, replace and delete with verified source snapshots and vector reuse.
- [x] Background ingestion jobs with persistent status, interruption recovery and bounded retries.

## P1 — enterprise governance

- [ ] Users, groups, roles and document-level access control enforced before retrieval.
- [ ] Multiple isolated knowledge bases and auditable administrative actions.
- [ ] PostgreSQL metadata, object storage and a durable job queue.
- [ ] Version history, rollback, backup and restore.
- [ ] Approved data-source connectors with incremental synchronization.

## P2 — quality and operations

- [x] Bounded workspace-local terminology dictionary and deterministic query expansion.
- [ ] Model-assisted query rewriting and multi-query retrieval.
- [ ] Table/layout understanding and richer document evidence.
- [x] Reproducible offline retrieval, citation, refusal and latency evaluation with zero API cost.
- [ ] Authorized live-provider quality, latency and monetary-cost evaluation.
- [ ] Metrics, tracing, rate limits, circuit breakers and operational dashboards.
- [ ] Container deployment, HTTPS, backup runbooks and multi-instance validation.

Every capability remains unchecked until implementation and tests exist. Live-provider evaluation
requires separate service, data and budget authorization.
