"""Tiny lexical regression comparison; never a semantic quality benchmark."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

from enterprise_rag.config import Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.schemas import QueryRequest, Strategy


def main() -> None:
    kb = KnowledgeBase(Settings(index_dir=Path("var/benchmark-index")))
    kb.build(Path("examples/documents"))
    questions = json.loads(Path("examples/questions.json").read_text())
    strategies: list[Strategy] = ["dense", "bm25", "hybrid"]
    results: dict[str, object] = {}
    summary: dict[str, str] = {}
    for strategy in strategies:
        rows: list[dict[str, object]] = []
        hits = 0
        for item in questions:
            answer = kb.query(QueryRequest(question=item["question"], strategy=strategy))
            assert kb.snapshot
            sources = [
                {
                    "source": kb.snapshot.documents_by_id[
                        kb.snapshot.by_id[h.chunk_id].document_id
                    ].source_name,
                    "page": kb.snapshot.by_id[h.chunk_id].page_number,
                }
                for h in answer.hits
            ]
            found = any(
                s["source"] == item["source"] and ("page" not in item or s["page"] == item["page"])
                for s in sources
            )
            if item["source"] is not None:
                hits += int(found)
            rows.append(
                {
                    "question": item["question"],
                    "gold": item["source"],
                    "hits": sources,
                    "found": found,
                    "status": answer.status,
                }
            )
        summary[strategy] = f"{hits}/9"
        results[strategy] = {"answerable_hit_at_5": f"{hits}/9", "questions": rows}
    report = {
        "label": "Original synthetic lexical smoke; fake embeddings; not semantic evaluation",
        "documents": 7,
        "chunks": 8,
        "answerable_questions": 9,
        "out_of_corpus_questions": 1,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ["numpy", "faiss-cpu", "rank-bm25"]},
        "results": results,
    }
    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/lexical_smoke.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
