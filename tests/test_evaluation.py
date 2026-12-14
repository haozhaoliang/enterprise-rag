from pathlib import Path

from pypdf import PdfReader

from scripts.benchmark_retrieval import load_items, percentile, ratio


def test_synthetic_evaluation_contract() -> None:
    root = Path(__file__).parents[1]
    items = load_items(root / "examples" / "questions.json")
    assert len(items) == 29
    assert sum(item.source is not None for item in items) == 25
    assert sum(item.source is None for item in items) == 4
    assert {item.language for item in items} == {"en", "zh"}
    assert len({item.category for item in items if item.source is not None}) == 8
    for item in items:
        if item.source is None:
            continue
        source = root / "examples" / "documents" / item.source
        assert source.is_file()
        if item.page is not None:
            assert source.suffix == ".pdf"
            assert item.page <= len(PdfReader(source).pages)


def test_evaluation_metric_helpers() -> None:
    assert ratio(3, 4) == 0.75
    assert ratio(0, 0) == 0.0
    assert percentile([1.0, 2.0, 3.0, 100.0], 0.50) == 2.0
    assert percentile([1.0, 2.0, 3.0, 100.0], 0.95) == 100.0
