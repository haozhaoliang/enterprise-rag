# Offline synthetic quality report

This report uses deterministic fake embeddings and synthetic enterprise documents. It is
a reproducible regression baseline, not evidence of real-model production accuracy.

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Citation | Refusal | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.8400 | 0.8400 | 0.8400 | 0.8400 | 0.8400 | 1.0000 | 0.586 | 0.802 |
| bm25 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.700 | 1.031 |
| hybrid | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.789 | 1.740 |

## Scope

- Documents: 7
- Questions: 29
- Answerable: 25
- Unanswerable: 4
- API/model cost: zero; no live provider was called
- Use the JSON artifact for per-question diagnostics
