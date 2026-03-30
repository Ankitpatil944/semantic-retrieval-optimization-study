# Semantic Retrieval using FAISS

## Objective

Develop a research-oriented semantic retrieval prototype that uses sentence embeddings and FAISS to retrieve relevant text chunks by meaning rather than exact keyword overlap. The project is intentionally lightweight, but it now includes enough experimentation and evaluation structure to resemble an early-stage retrieval research repo.

## Problem Statement

Keyword-based retrieval breaks down when relevant passages and user queries use different vocabulary. Semantic retrieval solves this by projecting both queries and documents into a dense vector space, where proximity reflects semantic similarity.

The practical question explored here is not only whether embedding-based retrieval works, but also how retrieval behavior changes under chunking choices and how semantic search compares to a simple lexical baseline on a small labeled query set.

## Approach

The system follows a compact retrieval pipeline:

1. Load a small corpus from `data/sample_docs.txt`.
2. Chunk documents using configurable window size and overlap.
3. Encode chunks with `sentence-transformers/all-MiniLM-L6-v2`.
4. Normalize vectors and build a FAISS inner-product index.
5. Retrieve top-k chunks for a query using dense similarity search.
6. Compare configurations through chunking and evaluation experiments.
7. Save the FAISS index and chunk metadata as reusable artifacts.

This repo also includes a lexical cosine baseline over bag-of-words counts to make the semantic retrieval results easier to interpret.

## Experiments

Two experiments are included:

1. `experiments/chunking_experiment.py`
   Compares retrieval outputs across multiple chunk-size and overlap settings to show how segmentation changes result quality and context preservation.

2. `experiments/retrieval_evaluation.py`
   Runs a small labeled benchmark from `data/eval_queries.json` and reports:
   - `Recall@k`
   - `MRR`

The evaluation compares:

- semantic retrieval using Sentence Transformers + FAISS
- a lexical baseline using bag-of-words cosine similarity

## Observations

This prototype is designed to surface a few realistic retrieval insights:

- semantic retrieval can recover relevant passages even with low word overlap
- chunk overlap usually improves robustness when relevant evidence sits near chunk boundaries
- smaller chunks improve specificity but can fragment context
- lexical retrieval remains useful as a baseline, especially on terminology-heavy queries
- even tiny labeled query sets are valuable for avoiding purely anecdotal conclusions

On the included dataset, the purpose of the metrics is qualitative comparison and pipeline validation rather than claiming benchmark performance.

## Status

Current status: research prototype with baseline evaluation

Implemented:

- dense embeddings with Sentence Transformers
- FAISS indexing and top-k semantic search
- configurable chunk size and overlap
- persisted FAISS index and metadata artifacts
- chunking sensitivity experiment
- lexical baseline retriever
- small labeled evaluation set
- retrieval metrics: `Recall@k` and `MRR`
- notebook-style demo scaffold

Future extensions:

- larger external corpora
- hybrid retrieval and reranking
- sentence-aware or document-structure-aware chunking
- automatic experiment logging and plots
- ANN index variants for scale testing

## Tech Stack

- Python 3.10+
- `sentence-transformers`
- `faiss-cpu`
- `numpy`
- `jupyter`

## Project Structure

```text
semantic-retrieval-optimization-study/
├── README.md
├── requirements.txt
├── artifacts/
├── data/
│   ├── eval_queries.json
│   └── sample_docs.txt
├── experiments/
│   ├── chunking_experiment.py
│   └── retrieval_evaluation.py
├── notebooks/
│   └── semantic_retrieval_demo.ipynb
└── src/
    ├── baseline.py
    ├── embedding.py
    ├── evaluation.py
    └── retrieval.py
```

## Setup

```bash
pip install -r requirements.txt
```

## Run Retrieval Demo

```bash
python -m src.retrieval
```

## Run Chunking Experiment

```bash
python experiments/chunking_experiment.py
```

## Run Evaluation

```bash
python experiments/retrieval_evaluation.py
```

## Launch Notebook

```bash
jupyter notebook notebooks/semantic_retrieval_demo.ipynb
```
