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
from typing import List, Self, Tuple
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
        self.documents = None
        self.processed_docs = None
        self.embedder = TfidfEmbedder()
        self.embedded_docs = None
        self._is_fitted = False

    def fit(self, documents: List[str]) -> Self:
        self.documents = documents
        self.processed_docs = [
            self.preprocessor.process_to_string(doc) for doc in documents
        ]
        self.embedded_docs = self.embedder.fit_embed(self.processed_docs)
        self._is_fitted = True
        return self

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        if not self._is_fitted:
            raise RuntimeError("TfidfSearcher must be fitted before searching")

        processed = self.preprocessor.process_to_string(query)
        embedded = self.embedder.embed(processed)

        # find top-k most similar documents
        res = top_k_similar(embedded, self.embedded_docs, k=top_k)
        return [(i, score, self.documents[i]) for i, score in res]


class SbertSearcher:
    def __init__(self):
        self.embedder = SBertEmbedder(model_name="all-MiniLM-L6-v2")
        self.documents = None
        self.embedded_docs = None
        self._is_fitted = False

    def fit(self, documents: List[str]) -> Self:
        self.documents = documents
        self.embedded_docs = self.embedder.embed_batch(documents)
        self._is_fitted = True
        return self

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        if not self._is_fitted:
            raise RuntimeError("SbertSearcher must be fitted before searching")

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

    tfidf = TfidfSearcher().fit(DOCUMENTS)
    sbert = SbertSearcher().fit(DOCUMENTS)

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
