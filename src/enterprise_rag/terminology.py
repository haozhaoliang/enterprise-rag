"""Bounded deterministic query expansion using a project-local terminology dictionary."""

from __future__ import annotations

import json
import re
from pathlib import Path

from enterprise_rag.config import RagError, Settings, safe_path
from enterprise_rag.tokenization import tokenize

MAX_TERMS = 100
MAX_ALIASES = 10
MAX_VARIANTS = 20
MAX_QUERY_CHARS = 4_000


class Terminology:
    def __init__(self, mapping: dict[str, tuple[str, ...]]) -> None:
        self.mapping = mapping

    @classmethod
    def load(cls, settings: Settings) -> Terminology:
        if settings.terminology_path is None:
            path = Path(__file__).with_name("terminology.json")
        else:
            candidate = settings.terminology_path
            path = safe_path(
                candidate if candidate.is_absolute() else settings.workspace / candidate,
                settings.workspace,
            )
        try:
            if path.stat().st_size > 64 * 1024:
                raise RagError("LIMIT_EXCEEDED", "Terminology file exceeds 64 KiB")
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RagError("INVALID_CONFIG", "Terminology file could not be loaded") from exc
        if not isinstance(payload, dict) or not 1 <= len(payload) <= MAX_TERMS:
            raise RagError("INVALID_CONFIG", "Terminology dictionary must contain 1 to 100 terms")
        mapping: dict[str, tuple[str, ...]] = {}
        for term, aliases in payload.items():
            if (
                not isinstance(term, str)
                or not 1 <= len(term.strip()) <= 100
                or not isinstance(aliases, list)
                or not 1 <= len(aliases) <= MAX_ALIASES
                or any(
                    not isinstance(alias, str) or not 1 <= len(alias.strip()) <= 100
                    for alias in aliases
                )
            ):
                raise RagError("INVALID_CONFIG", "Terminology entries are invalid")
            clean_term = term.strip()
            clean_aliases = tuple(dict.fromkeys(alias.strip() for alias in aliases))
            if clean_term.casefold() in {key.casefold() for key in mapping}:
                raise RagError("INVALID_CONFIG", "Terminology terms must be unique")
            mapping[clean_term] = clean_aliases
        return cls(mapping)

    @staticmethod
    def _replace(text: str, term: str, alias: str) -> str | None:
        if term.isascii() and any(character.isalnum() for character in term):
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            return pattern.sub(alias, text) if pattern.search(text) else None
        return text.replace(term, alias) if term in text else None

    def variants(self, question: str) -> list[str]:
        variants = [question]
        for term, aliases in self.mapping.items():
            current = variants.copy()
            for text in current:
                for alias in aliases:
                    replaced = self._replace(text, term, alias)
                    if replaced and replaced not in variants:
                        variants.append(replaced)
                        if len(variants) >= MAX_VARIANTS:
                            return variants
        return variants

    def expand(self, question: str) -> str:
        selected: list[str] = []
        total = 0
        for variant in self.variants(question):
            addition = len(variant) + (1 if selected else 0)
            if total + addition > MAX_QUERY_CHARS:
                break
            selected.append(variant)
            total += addition
        return " ".join(selected)

    def coverage(self, question: str, evidence_text: str) -> float:
        evidence_tokens = set(tokenize(evidence_text))
        scores: list[float] = []
        for variant in self.variants(question):
            query_tokens = set(tokenize(variant))
            scores.append(
                len(query_tokens.intersection(evidence_tokens)) / len(query_tokens)
                if query_tokens
                else 0.0
            )
        return max(scores, default=0.0)
