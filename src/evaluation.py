"""Evaluation helpers for comparing retrieval methods."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, List, Sequence


QueryItem = Dict[str, Any]
SearchFn = Callable[[str, int], List[Dict[str, Any]]]


def load_evaluation_queries(file_path: Path) -> List[QueryItem]:
    """Load evaluation queries with expected document ids."""
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def recall_at_k(results: Sequence[Dict[str, Any]], relevant_doc_ids: Sequence[int], k: int) -> float:
    """Return 1.0 if any relevant document appears in the top-k results, else 0.0."""
    predicted_doc_ids = [int(item["doc_id"]) for item in results[:k]]
    return float(any(doc_id in relevant_doc_ids for doc_id in predicted_doc_ids))


def reciprocal_rank(results: Sequence[Dict[str, Any]], relevant_doc_ids: Sequence[int]) -> float:
    """Compute reciprocal rank for the first relevant retrieved document."""
    for rank, item in enumerate(results, start=1):
        if int(item["doc_id"]) in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def evaluate_queries(
    queries: Sequence[QueryItem],
    search_fn: SearchFn,
    k: int = 3,
) -> Dict[str, Any]:
    """Evaluate a search function over a small labeled query set."""
    per_query: List[Dict[str, Any]] = []

    for item in queries:
        results = search_fn(str(item["query"]), k)
        metrics = {
            "query": item["query"],
            "expected_doc_ids": item["relevant_doc_ids"],
            "recall_at_k": recall_at_k(results, item["relevant_doc_ids"], k),
            "mrr": reciprocal_rank(results, item["relevant_doc_ids"]),
        }
        per_query.append(metrics)

    return {
        "k": k,
        "num_queries": len(queries),
        "mean_recall_at_k": mean(item["recall_at_k"] for item in per_query),
        "mean_mrr": mean(item["mrr"] for item in per_query),
        "per_query": per_query,
    }
