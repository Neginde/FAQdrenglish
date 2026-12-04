"""FAQ item — the unit stored in Qdrant and returned by retrieval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FAQItem:
    id: str
    question: str
    answer: str
    score: float = 0.0  # populated by retrieval
