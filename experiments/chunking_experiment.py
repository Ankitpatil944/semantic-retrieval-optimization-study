"""Compare retrieval output across different chunk sizes."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval import build_retrieval_system, semantic_search


def run_chunking_experiment() -> None:
    """
    Evaluate how chunk size changes top retrieval results.

    This is not a formal benchmark. It is an inspection-oriented experiment
    intended for research prototyping and qualitative analysis.
    """
    query = "What role do embeddings play in semantic retrieval?"
    settings = [
        {"chunk_size": 20, "overlap": 0},
        {"chunk_size": 35, "overlap": 10},
        {"chunk_size": 60, "overlap": 15},
    ]

    print("Chunking Experiment")
    print("=" * 80)
    print(f"Query: {query}\n")

    for setting in settings:
        system = build_retrieval_system(
            chunk_size=setting["chunk_size"],
            overlap=setting["overlap"],
        )
        results = semantic_search(
            query=query,
            index=system["index"],
            chunk_records=system["chunk_records"],
            model=system["model"],
            top_k=2,
        )

        print(
            f"Chunk Size: {setting['chunk_size']} words | "
            f"Overlap: {setting['overlap']} words"
        )
        print("-" * 80)
        for rank, result in enumerate(results, start=1):
            print(
                f"Rank {rank} | Score: {result['score']:.4f} | "
                f"Doc {result['doc_id']} | Chunk {result['chunk_id']}"
            )
            print(result["text"])
            print()


if __name__ == "__main__":
    run_chunking_experiment()
