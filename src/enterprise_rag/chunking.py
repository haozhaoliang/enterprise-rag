"""Fixed windows preserve exact text offsets and physical source locations."""

from enterprise_rag.config import RagError, Settings
from enterprise_rag.schemas import Chunk, TextUnit, stable_id


def split_units(units: list[TextUnit], settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for unit in units:
        for start in range(0, len(unit.text), settings.chunk_size - settings.overlap):
            end = min(start + settings.chunk_size, len(unit.text))
            text = unit.text[start:end]
            if text.strip():
                chunk_id = stable_id(
                    [
                        unit.document_id,
                        unit.unit_id,
                        "fixed-v1",
                        settings.chunk_size,
                        settings.overlap,
                        start,
                        end,
                        text,
                    ]
                )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=unit.document_id,
                        unit_id=unit.unit_id,
                        text=text,
                        char_start=start,
                        char_end=end,
                        page_number=unit.page_number,
                        line_start=None
                        if unit.page_number
                        else unit.text.count("\n", 0, start) + 1,
                        line_end=None
                        if unit.page_number
                        else unit.text.count("\n", 0, end - 1) + 1,
                    )
                )
                if len(chunks) > settings.max_chunks:
                    raise RagError("LIMIT_EXCEEDED", "Too many chunks")
            if end == len(unit.text):
                break
    if not chunks:
        raise RagError("NO_EXTRACTABLE_TEXT", "No nonempty chunks")
    return sorted(chunks, key=lambda chunk: chunk.chunk_id)
