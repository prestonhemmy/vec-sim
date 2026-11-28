#!/usr/bin/env python3
"""
Document Similarity Search Example

This script demonstrates how to build a simple semantic search system
using TextSim's embedding and similarity modules.

Usage:
    python examples/document_search.py          # side-by-side search demo
    python examples/document_search.py --eval   # Recall@3 / MRR on labeled queries

This example:
1. Builds a small document corpus
2. Fits BM25, TF-IDF and SBERT searchers on it
3. Prints each method's top results for a few queries (default), or
4. Scores each method on hand-labeled queries, split into exact-term and paraphrase queries (--eval)
"""
import argparse
import sys
import time
from typing import List, Self, Tuple
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.similarity import top_k_similar
from src.embeddings import TfidfEmbedder, SBertEmbedder
from src.preprocessing import TextPreprocessor
from src.retrieval import BM25Index


# Sample document corpus
DOCUMENTS = [
    "Machine learning is a subset of artificial intelligence that enables systems to learn from data.", # d0
    "Deep learning uses neural networks with many layers to model complex patterns in data.",           # d1
    "Natural language processing helps computers understand and generate human language.",              # d2
    "Computer vision allows machines to interpret and analyze visual information from images.",         # d3
    "Reinforcement learning trains agents to make decisions by rewarding desired behaviors.",           # d4
    "Data science combines statistics, programming, and domain knowledge to extract insights.",         # d5
    "Python is a popular programming language for data analysis and machine learning.",                 # d6
    "TensorFlow and PyTorch are leading frameworks for building neural network models.",                # d7
    "Transfer learning allows models trained on one task to be adapted for related tasks.",             # d8
    "Transformers have revolutionized NLP with their attention mechanism architecture.",                # d9
]

# Sample retrieval queries; (query, relevant doc ids, kind)
LABELED_QUERIES = [
    # exact-term: the query reuses the relevant document's words
    ("TensorFlow PyTorch frameworks",               {7},    "exact"),
    ("reinforcement learning rewards",              {4},    "exact"),
    ("attention mechanism architecture",            {9},    "exact"),
    ("statistics and domain knowledge",             {5},    "exact"),
    ("computer vision images",                      {3},    "exact"),

    # paraphrase: same meaning, little or no word overlap
    ("How do machines understand text?",            {2, 9}, "paraphrase"),
    ("Teaching a robot through trial and error",    {4},    "paraphrase"),
    ("Reusing a pretrained model on a new problem", {8},    "paraphrase"),
    ("Recognizing objects in photos",               {3},    "paraphrase"),
    ("Which libraries help build neural nets?",     {7},    "paraphrase"),
]

DEMO_QUERIES = [
    "How do neural networks learn patterns?",
    "What programming tools are used for AI?",
    "How do machines understand text?",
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


class BM25Searcher:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.preprocessor = TextPreprocessor(
            lowercase=True,
            remove_punct=True,
            remove_stop=True,
            lemmatize=True
        )
        self.index = BM25Index(k1=k1, b=b)
        self.documents = None
        self._is_fitted = False

    def fit(self, documents: List[str]) -> Self:
        self.documents = documents
        self.index.fit([self.preprocessor.process(doc) for doc in documents])
        self._is_fitted = True
        return self

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        if not self._is_fitted:
            raise RuntimeError("BM25Searcher must be fitted before searching")

        # find the top-k most relevant documents
        res = self.index.search(self.preprocessor.process(query), k=top_k)
        return [(i, score, self.documents[i]) for i, score in res]


def evaluate(searchers: dict, k: int = 3) -> None:
    """
    Print Recall@k and MRR per method, split by query kind.

        Recall@k = num relevant docs in top k / total num relevant docs
             MRR = Mean Reciprocal Rank
                 = (1 / num queries) * ∑ᵢ ( 1 / rankᵢ) for all queries i
    """
    print(f"\n{'Method':<8} {'Queries':<11} {'Recall@' + str(k):>9} {'MRR':>6}")

    for name, searcher in searchers.items():
        for kind in ("exact", "paraphrase", "all"):
            subset = [(q, rel) for q, rel, t in LABELED_QUERIES if kind in (t, "all")]
            recall = mrr = 0.0
            for query, relevant in subset:
                # score > 0: a zero lexical score means "no match", not a retrieval
                ranked = [i for i, score, _ in searcher.search(query, top_k=len(DOCUMENTS))
                          if score > 0]
                recall += len(relevant & set(ranked[:k])) / len(relevant)
                mrr += next((1 / r for r, i in enumerate(ranked, 1) if i in relevant), 0.0)
            print(f"{name:<8} {kind:<11} {recall / len(subset):>9.3f} {mrr / len(subset):>6.3f}")

def print_results(results: List[Tuple[int, float, str]], method: str, width: int = 60) -> None:
    """
    Print one method's ranked results as table rows.

    The method name appears on the first row only, so each method's results
    read as one group under the header printed by demo().
    """
    if not results:
        print(f"{method:<8} {'-':>4} {'-':>4} {'-':>7}  (no matching terms)")
        return

    for rank, (i, score, text) in enumerate(results, 1):
        label = method if rank == 1 else ""
        snippet = text if len(text) <= width else text[:width - 3] + "..."
        print(f"{label:<8} {rank:>4} {i:>4} {score:>7.4f}  {snippet}")

def demo(searchers: dict, queries: List[str], k: int = 3) -> None:
    """
    Print the top-k results per method for each query, followed by each
    method's top document and search latency.
    """
    for query in queries:
        print(f'\nQuery: "{query}"\n')
        print(f"{'Method':<8} {'Rank':>4} {'Doc':>4} {'Score':>7}  Text")

        tops, latency = {}, {}
        for name, searcher in searchers.items():
            start = time.perf_counter()
            res = searcher.search(query, top_k=k)
            latency[name] = (time.perf_counter() - start) * 1000
            tops[name] = res[0][0] if res else "-"
            print_results(res, name)

        print("\nTop doc:      " + ", ".join(f"{n}={d}" for n, d in tops.items()))
        print("Latency (ms): " + ", ".join(f"{n}={t:.2f}" for n, t in latency.items()))


def main():
    parser = argparse.ArgumentParser(
        description="Compare BM25, TF-IDF, and SBERT document search."
    )
    parser.add_argument(
        "--eval", action="store_true",
        help="print Recall@3 and MRR on LABELED_QUERIES; overrides demo run"
    )
    args = parser.parse_args()

    searchers = {
        "BM25":   BM25Searcher().fit(DOCUMENTS),
        "TF-IDF": TfidfSearcher().fit(DOCUMENTS),
        "SBERT":  SbertSearcher().fit(DOCUMENTS),
    }

    if args.eval:
        evaluate(searchers)
    else:
        demo(searchers, DEMO_QUERIES)


if __name__ == "__main__":
    main()
