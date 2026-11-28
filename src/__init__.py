"""
VecSim: A Vector Similarity Search Toolkit

A comprehensive library for text similarity computation, providing
multiple embedding methods and similarity metrics for benchmarking
and production use.

Quick Start:
    >>> from vecsim.similarity import cosine_similarity, jaccard_similarity
    >>> from vecsim.embeddings import SBertEmbedder
    >>> from vecsim.preprocessing import TextPreprocessor

    >>> # Using SBERT embeddings with cosine similarity
    >>> embedder = SBertEmbedder()
    >>> vec1 = embedder.embed("Machine learning is fascinating")
    >>> vec2 = embedder.embed("AI and deep learning are interesting")
    >>> cosine_similarity(vec1, vec2)
    0.5728...

    >>> # Using Jaccard similarity with preprocessing
    >>> preprocessor = TextPreprocessor(remove_stop=True, lemmatize=True)
    >>> tokens1 = preprocessor("The cats are running quickly")
    >>> tokens2 = preprocessor("A cat runs fast")
    >>> jaccard_similarity(tokens1, tokens2)
    0.5
"""

# Available submodules
from . import similarity
from . import embeddings
from . import preprocessing
from . import processing
from . import vectorstore
from . import rag

# Promote most-used symbols
from .similarity import cosine_similarity
from .embeddings import SBertEmbedder, TfidfEmbedder
from .retrieval import BM25Index
from .preprocessing import TextPreprocessor
from .processing import batch_embed
from .vectorstore import FaissStore
from .rag import VecSimRetriever, ConversationalRAGAgent, build_rag_chain

# Metadata
__version__ = "0.1.0"
__author__ = "Preston Hemmy"

__all__ = [
    # Submodules
    "similarity",
    "embeddings",
    "retrieval",
    "preprocessing",
    "processing",
    "vectorstore",
    "rag",

    # Convenience exports
    "cosine_similarity",
    "SBertEmbedder",
    "TfidfEmbedder",
    "BM25Index",
    "TextPreprocessor",
    "batch_embed",
    "FaissStore",
    "VecSimRetriever",
    "ConversationalRAGAgent",
    "build_rag_chain"
]