# Synthetic demonstration corpus

All documents in `documents/` and questions in `questions.json` were authored for this
project. Organizations, policies and currency units are fictional. No customer,
training-course or third-party business data is included.

Recreate the corpus with `python scripts/create_examples.py`. The PDF contains two
text-layer pages generated with pypdf. It is not an OCR example.

The 29-question set covers seven policy domains plus terminology cases, English and Chinese
queries, physical PDF pages and four out-of-scope questions. It supports a reproducible offline
regression report. It is not a held-out semantic dataset and must not be used to claim LLM accuracy
or production quality.
