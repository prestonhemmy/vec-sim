"""
Text Embedding Module

This module provides various methods for converting text into dense vector
representations, from classical TF-IDF to modern transformer-based approaches.

Embedding Comparison:
--------------------
| Method | Dimensions | Speed    | Semantic | Use Case                    |
|--------|------------|----------|----------|-----------------------------|
| TF-IDF | Variable   | Fastest  | Low      | Keyword matching, baselines |
| BERT   | 768        | Slow     | High     | General NLP tasks           |
| SBERT  | 384/768    | Medium   | High     | Similarity search, ranking  |
"""

from .tfidf import TfidfEmbedder
from .bert import BertEmbedder, embed_with_bert
from .sbert import SBertEmbedder, embed_with_sbert

__all__ = [
    # TF-IDF
    "TfidfEmbedder",

    # BERT
    "BertEmbedder",
    "embed_with_bert",

    # SBERT
    "SBertEmbedder",
    "embed_with_sbert",
]