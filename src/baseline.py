"""Lightweight lexical baseline for retrieval comparisons."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Sequence


TOKEN_PATTERN = re.compile(r"\b[a-z0-9]+\b")


def tokenize(text: str) -> List[str]:
    """Lowercase tokenization for a simple lexical baseline."""
    return TOKEN_PATTERN.findall(text.lower())


def cosine_similarity(counter_a: Counter[str], counter_b: Counter[str]) -> float:
    """Compute cosine similarity over bag-of-words counters."""
    if not counter_a or not counter_b:
        return 0.0

    intersection = set(counter_a) & set(counter_b)
    numerator = sum(counter_a[token] * counter_b[token] for token in intersection)
    norm_a = math.sqrt(sum(value * value for value in counter_a.values()))
    norm_b = math.sqrt(sum(value * value for value in counter_b.values()))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return numerator / (norm_a * norm_b)


def lexical_search(
    query: str,
    chunk_records: Sequence[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rank chunks with a simple cosine-over-term-frequency baseline."""
    query_counter = Counter(tokenize(query))
    scored_results: List[Dict[str, Any]] = []

    for record in chunk_records:
        chunk_counter = Counter(tokenize(str(record["text"])))
        score = cosine_similarity(query_counter, chunk_counter)
        enriched_record = dict(record)
        enriched_record["score"] = float(score)
        scored_results.append(enriched_record)

    scored_results.sort(key=lambda item: item["score"], reverse=True)
    return scored_results[:top_k]
