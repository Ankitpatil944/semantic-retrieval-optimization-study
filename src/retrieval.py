"""Semantic retrieval pipeline backed by FAISS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import faiss
import numpy as np

from src.embedding import embed_texts, load_embedding_model, normalize_embeddings


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_docs.txt"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def load_documents(file_path: Path) -> List[str]:
    """
    Load documents from a plain text file.

    Each non-empty line is treated as one source document to keep the demo simple.
    """
    with file_path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def chunk_text(text: str, chunk_size: int = 40, overlap: int = 0) -> List[str]:
    """
    Split a document into fixed-size word chunks.

    Overlap lets neighboring chunks share context, which is a common retrieval
    design choice in research prototypes.
    """
    words = text.split()
    if not words:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    chunks: List[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def prepare_chunks(
    documents: Sequence[str],
    chunk_size: int = 40,
    overlap: int = 0,
) -> List[Dict[str, Any]]:
    """Create chunk records with document and chunk identifiers."""
    chunk_records: List[Dict[str, Any]] = []

    for doc_id, document in enumerate(documents):
        for chunk_id, chunk in enumerate(
            chunk_text(document, chunk_size=chunk_size, overlap=overlap)
        ):
            chunk_records.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "text": chunk,
                }
            )

    return chunk_records


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS index using inner product on normalized embeddings.
    """
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def save_retrieval_artifacts(
    index: faiss.IndexFlatIP,
    chunk_records: Sequence[Dict[str, Any]],
    output_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Path]:
    """Persist the FAISS index and chunk metadata for reuse."""
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "semantic.index"
    metadata_path = output_dir / "chunk_metadata.json"

    faiss.write_index(index, str(index_path))
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(list(chunk_records), handle, indent=2)

    return {
        "index_path": index_path,
        "metadata_path": metadata_path,
    }


def load_retrieval_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Load a saved FAISS index and its chunk metadata."""
    index_path = artifacts_dir / "semantic.index"
    metadata_path = artifacts_dir / "chunk_metadata.json"

    index = faiss.read_index(str(index_path))
    with metadata_path.open("r", encoding="utf-8") as handle:
        chunk_records = json.load(handle)

    return {
        "index": index,
        "chunk_records": chunk_records,
    }


def semantic_search(
    query: str,
    index: faiss.IndexFlatIP,
    chunk_records: Sequence[Dict[str, Any]],
    model,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Encode a query, search the index, and return ranked results."""
    query_embedding = embed_texts([query], model)
    query_embedding = normalize_embeddings(query_embedding)

    scores, indices = index.search(query_embedding, top_k)
    results: List[Dict[str, Any]] = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        result = dict(chunk_records[idx])
        result["score"] = float(score)
        results.append(result)

    return results


def build_retrieval_system(
    chunk_size: int = 40,
    overlap: int = 0,
    save_artifacts: bool = False,
) -> Dict[str, Any]:
    """Create the end-to-end retrieval components for the demo."""
    documents = load_documents(DATA_PATH)
    chunk_records = prepare_chunks(documents, chunk_size=chunk_size, overlap=overlap)

    model = load_embedding_model()
    chunk_texts = [record["text"] for record in chunk_records]
    embeddings = embed_texts(chunk_texts, model)
    normalized_embeddings = normalize_embeddings(embeddings)
    index = build_faiss_index(normalized_embeddings)

    system: Dict[str, Any] = {
        "documents": documents,
        "chunk_records": chunk_records,
        "model": model,
        "index": index,
    }
    if save_artifacts:
        system["artifacts"] = save_retrieval_artifacts(index, chunk_records)
    return system


def run_demo() -> None:
    """Run a small retrieval example from the sample dataset."""
    query = "How can vector databases improve semantic search?"
    system = build_retrieval_system(chunk_size=35, overlap=10, save_artifacts=True)

    results = semantic_search(
        query=query,
        index=system["index"],
        chunk_records=system["chunk_records"],
        model=system["model"],
        top_k=3,
    )

    print(f"Query: {query}\n")
    for rank, result in enumerate(results, start=1):
        print(f"Rank {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Document ID: {result['doc_id']}, Chunk ID: {result['chunk_id']}")
        print(f"Text: {result['text']}\n")

    if "artifacts" in system:
        print("Saved artifacts:")
        print(f"Index: {system['artifacts']['index_path']}")
        print(f"Metadata: {system['artifacts']['metadata_path']}")


if __name__ == "__main__":
    run_demo()
