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

class TfidfSearcher:
    def __init__(self):
        self.preprocessor = TextPreprocessor(
            lowercase=True,
            remove_punct=True,
            remove_stop=True,
            lemmatize=True
        )
        self.docuemnts = None
        self.processed_docs = None
        self.embedder = TfidfEmbedder()
        self.embedded_docs = None

    def fit(self, documents: List[str]) -> None:
        self.documents = documents
        self.processed_docs = [
            self.preprocessor.process_to_string(doc) for doc in documents
        ]
        self.embedded_docs = self.embedder.fit_embed(self.processed_docs)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        processed = self.preprocessor.process_to_string(query)
        embedded = self.embedder.embed(processed)

        # find top-k most similar documents
        res = top_k_similar(embedded, self.embedded_docs, k=top_k)
        return [(i, score, self.documents[i]) for i, score in res]


class SbertSearcher:
    def __init__(self):
        self.embedder = SBertEmbedder(model_name="all-MiniLM-L6-v2")
        self.docuemnts = None
        self.embedded_docs = None

    def fit(self, documents: List[str]) -> None:
        self.documents = documents
        self.embedded_docs = self.embedder.embed_batch(documents)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        embedded = self.embedder.embed(query)

        # find top-k most similar documents
        res = top_k_similar(embedded, self.embedded_docs, k=top_k)
        return [(i, score, self.documents[i]) for i, score in res]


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

    tfidf = TfidfSearcher()
    tfidf.fit(DOCUMENTS)
    sbert = SbertSearcher()
    sbert.fit(DOCUMENTS)

    for query in queries:
        print(f"\n\nQuery: \"{query}\"\n")

        print("_" * 92)

        # TF-IDF search
        start = time.perf_counter()
        tfidf_res = tfidf.search(query)
        tfidf_time = time.perf_counter() - start
        print_results(tfidf_res, f"TF-IDF ({tfidf_time:.3f} seconds)")

        # SBERT search
        start = time.perf_counter()
        sbert_res = sbert.search(query)
        sbert_time = time.perf_counter() - start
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

# ---

# preprocessor = None
# processed_docs = None
#
# embedder_tfidf = None
# embedded_docs_tfidf = None
#
# def search_tfidf(query: str, documents: List[str],
#                 top_k: int = 3) -> List[Tuple[int, float, str]]:
#     """Search using TF-IDF embeddings."""
#
#     # Preprocess for TF-IDF (expects tokens as strings)
#     global preprocessor
#     global processed_docs
#     if preprocessor is None:
#         preprocessor = TextPreprocessor(
#             lowercase=True,
#             remove_punct=True,
#             remove_stop=True,
#             lemmatize=True
#         )
#     if processed_docs is None:
#         processed_docs = [preprocessor.process_to_string(doc) for doc in documents]
#
#     processed_query = preprocessor.process_to_string(query)
#
#     # Fit TF-IDF on corpus
#     global embedder_tfidf
#     global embedded_docs_tfidf
#     if embedder_tfidf is None:
#         embedder_tfidf = TfidfEmbedder()
#     if embedded_docs_tfidf is None:
#         embedder_tfidf.fit_embed(processed_docs)
#
#     embedded_query = embedder_tfidf.embed(processed_query)
#
#     # Find top-k most similar documents
#     res = top_k_similar(embedded_query, embedded_docs_tfidf, k=top_k)
#
#     return [(i, score, documents[i]) for i, score in res]
#
# def search_sbert(query: str, documents: List[str],
#                  top_k: int = 3) -> List[Tuple[int, float, str]]:
#     """Search using SBERT embeddings."""
#     embedder = SBertEmbedder(model_name="all-MiniLM-L6-v2")
#
#     # Embed all documents
#     embedded_docs = embedder.embed_batch(documents)
#     embedded_query = embedder.embed(query)
#
#     # Find top-k most similar documents
#     res = top_k_similar(embedded_query, embedded_docs, k=top_k)
#
#     return [(i, score, documents[i]) for i, score in res]