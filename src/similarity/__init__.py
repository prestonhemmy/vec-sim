"""
Similarity Metrics Module

This module provides various similarity and distance metrics for comparing
text representations, from simple set-based methods to vector space measures.
"""

from .jaccard import (
    jaccard_similarity,
    jaccard_distance,
    find_most_similar_jaccard,
)

from .cosine import (
    cosine_similarity,
    cosine_distance,
    pairwise_cosine_similarity,
    find_most_similar_cosine,
    top_k_similar,
)

__all__ = [
    # Jaccard
    "jaccard_similarity",
    "jaccard_distance",
    "find_most_similar_jaccard",

    # Cosine
    "cosine_similarity",
    "cosine_distance",
    "pairwise_cosine_similarity",
    "find_most_similar_cosine",
    "top_k_similar",
]