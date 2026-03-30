"""Run a small semantic-vs-lexical retrieval evaluation."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import lexical_search
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.retrieval import build_retrieval_system, semantic_search


EVAL_PATH = PROJECT_ROOT / "data" / "eval_queries.json"


def print_summary(name: str, summary: dict) -> None:
    """Pretty-print aggregate metrics and per-query scores."""
    print(name)
    print("-" * 80)
    print(f"Queries: {summary['num_queries']}")
    print(f"Recall@{summary['k']}: {summary['mean_recall_at_k']:.3f}")
    print(f"MRR: {summary['mean_mrr']:.3f}")
    print()

    for item in summary["per_query"]:
        print(f"Query: {item['query']}")
        print(f"Expected docs: {item['expected_doc_ids']}")
        print(
            f"Recall@{summary['k']}: {item['recall_at_k']:.1f} | "
            f"MRR: {item['mrr']:.3f}"
        )
        print()


def run_evaluation() -> None:
    """Compare semantic retrieval against a lexical baseline."""
    system = build_retrieval_system(chunk_size=35, overlap=10)
    queries = load_evaluation_queries(EVAL_PATH)

    semantic_summary = evaluate_queries(
        queries,
        search_fn=lambda query, k: semantic_search(
            query=query,
            index=system["index"],
            chunk_records=system["chunk_records"],
            model=system["model"],
            top_k=k,
        ),
        k=3,
    )

    lexical_summary = evaluate_queries(
        queries,
        search_fn=lambda query, k: lexical_search(
            query=query,
            chunk_records=system["chunk_records"],
            top_k=k,
        ),
        k=3,
    )

    print("Retrieval Evaluation")
    print("=" * 80)
    print_summary("Semantic Retrieval", semantic_summary)
    print_summary("Lexical Baseline", lexical_summary)


if __name__ == "__main__":
    run_evaluation()
