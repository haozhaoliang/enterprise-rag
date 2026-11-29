# Synthetic demonstration corpus

All documents in `documents/` and questions in `questions.json` were authored for this
project. Organizations, policies and currency units are fictional. No customer,
training-course or third-party business data is included.

Recreate the corpus with `python scripts/create_examples.py`. The PDF contains two
text-layer pages generated with pypdf. It is not an OCR example.

The small question set is a lexical engineering smoke benchmark. It is not a held-out
semantic evaluation set and must not be used to claim LLM accuracy or production quality.
