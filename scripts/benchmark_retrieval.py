"""Reproducible offline retrieval/citation/refusal evaluation on synthetic documents."""

from __future__ import annotations

import json
import math
import platform
import statistics
from importlib.metadata import version
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from enterprise_rag.config import Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.schemas import Contract, QueryRequest, Strategy


class EvaluationItem(Contract):
    id: str = Field(pattern=r"^Q[0-9]{2}$")
    question: str = Field(min_length=1, max_length=1000)
    source: str | None
    page: int | None = Field(default=None, ge=1)
    category: str = Field(min_length=1, max_length=50)
    language: Literal["en", "zh"]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.source is None and self.page is not None:
            raise ValueError("Unanswerable items cannot require a page")
        return self


def load_items(path: Path) -> list[EvaluationItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Evaluation questions must be a list")
    items = [EvaluationItem.model_validate(item) for item in payload]
    if len({item.id for item in items}) != len(items):
        raise ValueError("Evaluation question IDs must be unique")
    return items


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(0, math.ceil(quantile * len(ordered)) - 1)
    return round(ordered[position], 3)


def ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def evaluate_strategy(
    kb: KnowledgeBase, items: list[EvaluationItem], strategy: Strategy
) -> dict[str, object]:
    if kb.snapshot is None:
        raise RuntimeError("Evaluation index is not ready")
    answerable = [item for item in items if item.source is not None]
    unanswerable = [item for item in items if item.source is None]
    hit_counts = {1: 0, 3: 0, 5: 0}
    reciprocal_rank_total = 0.0
    citation_correct = answered_correct = refusal_correct = 0
    latencies: list[float] = []
    rows: list[dict[str, object]] = []
    for item in items:
        answer = kb.query(QueryRequest(question=item.question, strategy=strategy, top_k=5))
        latencies.append(answer.timings_ms["total"])
        ranked_sources = [
            (
                kb.snapshot.documents_by_id[
                    kb.snapshot.by_id[hit.chunk_id].document_id
                ].source_name,
                kb.snapshot.by_id[hit.chunk_id].page_number,
            )
            for hit in answer.hits
        ]
        rank: int | None = None
        if item.source is not None:
            rank = next(
                (
                    position
                    for position, (source, page) in enumerate(ranked_sources, 1)
                    if source == item.source and (item.page is None or page == item.page)
                ),
                None,
            )
            if rank is not None:
                reciprocal_rank_total += 1 / rank
                for cutoff in hit_counts:
                    hit_counts[cutoff] += int(rank <= cutoff)
            citation_ok = any(
                citation.source_name == item.source
                and (item.page is None or citation.page_number == item.page)
                for citation in answer.citations
            )
            citation_correct += int(citation_ok)
            answered_correct += int(answer.status == "answered")
        else:
            citation_ok = not answer.citations
            refusal_correct += int(answer.status == "insufficient_evidence")
        rows.append(
            {
                "id": item.id,
                "category": item.category,
                "language": item.language,
                "gold_source": item.source,
                "gold_page": item.page,
                "rank": rank,
                "status": answer.status,
                "citation_correct": citation_ok,
                "latency_ms": answer.timings_ms["total"],
            }
        )
    return {
        "metrics": {
            "hit_at_1": ratio(hit_counts[1], len(answerable)),
            "hit_at_3": ratio(hit_counts[3], len(answerable)),
            "hit_at_5": ratio(hit_counts[5], len(answerable)),
            "mrr_at_5": round(reciprocal_rank_total / len(answerable), 4),
            "citation_accuracy": ratio(citation_correct, len(answerable)),
            "answerable_response_accuracy": ratio(answered_correct, len(answerable)),
            "unanswerable_refusal_accuracy": ratio(refusal_correct, len(unanswerable)),
            "latency_p50_ms": round(statistics.median(latencies), 3),
            "latency_p95_ms": percentile(latencies, 0.95),
        },
        "questions": rows,
    }


def markdown_report(report: dict[str, object]) -> str:
    results = report["results"]
    if not isinstance(results, dict):
        raise ValueError("Invalid evaluation report")
    lines = [
        "# Offline synthetic quality report",
        "",
        "This report uses deterministic fake embeddings and synthetic enterprise documents. It is",
        "a reproducible regression baseline, not evidence of real-model production accuracy.",
        "",
        "| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Citation | Refusal | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in ("dense", "bm25", "hybrid"):
        result = results[strategy]
        if not isinstance(result, dict) or not isinstance(result.get("metrics"), dict):
            raise ValueError("Invalid strategy result")
        metrics = result["metrics"]
        lines.append(
            f"| {strategy} | {metrics['hit_at_1']:.4f} | {metrics['hit_at_3']:.4f} | "
            f"{metrics['hit_at_5']:.4f} | {metrics['mrr_at_5']:.4f} | "
            f"{metrics['citation_accuracy']:.4f} | "
            f"{metrics['unanswerable_refusal_accuracy']:.4f} | "
            f"{metrics['latency_p50_ms']:.3f} | {metrics['latency_p95_ms']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            f"- Documents: {report['documents']}",
            f"- Questions: {report['questions']}",
            f"- Answerable: {report['answerable_questions']}",
            f"- Unanswerable: {report['unanswerable_questions']}",
            "- API/model cost: zero; no live provider was called",
            "- Use the JSON artifact for per-question diagnostics",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    kb = KnowledgeBase(
        Settings(workspace=root, index_dir=Path("var/benchmark-index"), threshold=0.30)
    )
    kb.build(root / "examples" / "documents")
    items = load_items(root / "examples" / "questions.json")
    strategies: list[Strategy] = ["dense", "bm25", "hybrid"]
    results = {strategy: evaluate_strategy(kb, items, strategy) for strategy in strategies}
    report: dict[str, object] = {
        "label": "Synthetic offline regression; fake embeddings; no live model calls",
        "documents": len(kb.documents()),
        "chunks": len(kb.snapshot.chunks) if kb.snapshot else 0,
        "questions": len(items),
        "answerable_questions": sum(item.source is not None for item in items),
        "unanswerable_questions": sum(item.source is None for item in items),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ["numpy", "faiss-cpu", "rank-bm25"]},
        "results": results,
    }
    output = root / "benchmarks"
    output.mkdir(exist_ok=True)
    (output / "offline_quality.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "OFFLINE_QUALITY.md").write_text(markdown_report(report), encoding="utf-8")
    print(markdown_report(report))


if __name__ == "__main__":
    main()
