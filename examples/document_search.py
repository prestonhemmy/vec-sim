#!/usr/bin/env python3
"""
Document Similarity Search Example

This script demonstrates how to build a simple semantic search system
using TextSim's embedding and similarity modules.

Usage:
    python examples/document_search.py

This example:
1. Creates a small document corpus
2. Embeds documents using different methods (TF-IDF, BERT, SBERT)
3. Performs similarity search with a query
4. Compares results across methods
"""

import sys
import time
from typing import List, Tuple
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.similarity import top_k_similar
from src.embeddings import TfidfEmbedder, SBertEmbedder
from src.preprocessing import TextPreprocessor


# Sample document corpus
DOCUMENTS = [
    "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
    "Deep learning uses neural networks with many layers to model complex patterns in data.",
    "Natural language processing helps computers understand and generate human language.",
    "Computer vision allows machines to interpret and analyze visual information from images.",
    "Reinforcement learning trains agents to make decisions by rewarding desired behaviors.",
    "Data science combines statistics, programming, and domain knowledge to extract insights.",
    "Python is a popular programming language for data analysis and machine learning.",
    "TensorFlow and PyTorch are leading frameworks for building neural network models.",
    "Transfer learning allows models trained on one task to be adapted for related tasks.",
    "Transformers have revolutionized NLP with their attention mechanism architecture.",
]


def search_tfif(query: str, documents: List[str],
                top_k: int = 3) -> List[Tuple[int, float, str]]:
    """Search using TF-IDF embeddings."""

    # Preprocess for TF-IDF (expects tokens as strings)
    preprocessor = TextPreprocessor(
        lowercase=True,
        remove_punct=True,
        remove_stop=True,
        lemmatize=True
    )

    processed_docs = [preprocessor.process_to_string(doc) for doc in documents]
    processed_query = preprocessor.process_to_string(query)

    # Fit TF-IDF on corpus
    embedder = TfidfEmbedder()
    embedded_docs = embedder.fit_embed(processed_docs)
    embedded_query = embedder.embed(processed_query)

    # Find top-k most similar documents
    res = top_k_similar(embedded_query, embedded_docs, k=top_k)

    return [(i, score, documents[i]) for i, score in res]


def search_sbert(query: str, documents: List[str],
                 top_k: int = 3) -> List[Tuple[int, float, str]]:
    """Search using SBERT embeddings."""
    embedder = SBertEmbedder(model_name="all-MiniLM-L6-v2")

    # Embed all documents
    embedded_docs = embedder.embed_batch(documents)
    embedded_query = embedder.embed(query)

    # Find top-k most similar documents
    res = top_k_similar(embedded_query, embedded_docs, k=top_k)

    return [(i, score, documents[i]) for i, score in res]


def print_results(results: List[Tuple[int, float, str]], method: str):
    """Print search results."""
    # print(f"\n{'_' * 92}")
    print(f"\n {method} Results:")
    # print("=" * 92)
    for rank, (i, score, text) in enumerate(results, 1):
        print(f"\n #{rank}. (score: {score:.4f})")
        print(f"  Doc {i}: {text[:80]}...")


def main():
    print("\n\n\t\t\t\tVecSim Document Search Demo")
    print("=" * 92)

    # Examples queries
    queries = [
        "How do neural networks learn patterns?",
        "What programming tools are used for AI?",
        "How do machines understand text?",
    ]

    for query in queries:
        print(f"\n\nQuery: \"{query}\"\n")

        print("_" * 92)

        # TF-IDF search
        start = time.time()
        tfidf_res = search_tfif(query, DOCUMENTS)
        tfidf_time = time.time() - start
        print_results(tfidf_res, f"TF-IDF ({tfidf_time:.3f} seconds)")

        # SBERT search
        start = time.time()
        sbert_res = search_sbert(query, DOCUMENTS)
        sbert_time = time.time() - start
        print_results(sbert_res, f"SBERT ({sbert_time:.3f} seconds)")

        # Compare rankings
        print("\n  Ranking Comparison:")
        tfidf_top = tfidf_res[0][0]
        sbert_top = sbert_res[0][0]

        if tfidf_top == sbert_top:
            print(f"  ✓ Both methods agree on top result (Doc {tfidf_top})")
        else:
            print(f"  ✗ Methods disagree: TF-IDF={tfidf_top}, SBERT={sbert_top}")

        print(f"\n{'=' * 92}")


if __name__ == "__main__":
    main()
