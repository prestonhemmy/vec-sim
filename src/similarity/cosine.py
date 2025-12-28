"""
Cosine Similarity Implementation

Cosine similarity measures the cosine of the angle between two vectors,
providing a metric for orientation rather than magnitude. This makes it
ideal for comparing document embeddings where vector length shouldn't
affect similarity.

Range: [-1, 1] for general vectors, [0, 1] for non-negative vectors
"""

import numpy as np
from numpy.typing import ArrayLike
from typing import List, Tuple


def cosine_similarity(vector_1: ArrayLike, vector_2: ArrayLike) -> float:
    """
    Calculate the cosine similarity between two vectors.

    The cosine similarity is defined as:
        cos(θ) = (A · B) / (||A|| × ||B||)

    Args:
        vector_1: First vector
        vector_2: Second vector

    Returns:
        Similarity score. Returns 0.0 if either vector has zero magnitude

    Examples:
        >>> cosine_similarity([1, 0, 0], [1, 0, 0])
        1.0
        >>> cosine_similarity([1, 0, 0], [0, 1, 0])
        0.0
        >>> cosine_similarity([1, 1], [1, 1])
        1.0
    """
    v1 = np.asarray(vector_1, dtype=np.float64)
    v2 = np.asarray(vector_2, dtype=np.float64)

    norm_1 = np.linalg.norm(v1)
    norm_2 = np.linalg.norm(v2)

    # check if zero-length
    if norm_1 == 0 or norm_2 == 0:
        return 0.0

    return float(np.dot(v1, v2) / (norm_1 * norm_2))


def cosine_distance(vector_1: ArrayLike, vector_2: ArrayLike) -> float:
    """
    Calculate the cosine distance between two vectors.

    The cosine distance is defined as: 1 - similarity

    Args:
        vector_1: First vector
        vector_2: Second vector

    Returns:
        Distance score between 0.0 and 2.0
    """
    return 1.0 - cosine_similarity(vector_1, vector_2)


def pairwise_cosine_similarity(vectors: ArrayLike) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix for a collection of vectors.

    Pairwise cosine similarity is defined as:
        S = V̂V̂ᵀ   where V is the n_samples x n_features matrix,
                        V̂ is the row-normalized version of V,
                        where each row i is defined as v̂ᵢ = vᵢ / ||vᵢ||


    Args:
        vectors: 2D array of shape (n_samples, n_features)

    Returns:
        Similarity matrix of shape (n_samples, n_samples)
    """
    vectors = np.asarray(vectors, dtype=np.float64)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1  # avoid divide by zero
    normalized = vectors / norms

    return normalized @ normalized.T


def find_most_similar_cosine(query: ArrayLike, corpus: ArrayLike) -> Tuple[int, float]:
    """
    Find the most similar vector in a corpus using cosine similarity.

    Args:
        query: Query vector of shape (n_features,)
        corpus: Collection of vectors of shape (n_samples, n_features)

    Returns:
        Tuple of (index of most similar vector, similarity score)

    Raises:
        ValueError: If corpus is empty
    """
    corpus = np.asarray(corpus)

    if corpus.size == 0:
        raise ValueError('Corpus cannot be empty')

    query = np.asarray(query)

    best_index, best_score = 0, -float('inf')

    for i in range(len(corpus)):
        score = cosine_similarity(query, corpus[i])
        if score > best_score:
            best_score = score
            best_index = i

    return best_index, best_score


def top_k_similar(query: ArrayLike, corpus: ArrayLike, k: int = 5) -> List[Tuple[int, float]]:
    """
    Find the k most similar vectors in a corpus using cosine similarity.

    Args:
        query: Query vector
        corpus: Collection of vectors
        k: Number of most similar vectors to return

    Returns:
        List of (index, similarity_score) tuples, sorted by similarity in descending order
    """
    corpus = np.asarray(corpus)
    query = np.asarray(query)

    scores = [(i, cosine_similarity(query, corpus[i])) for i in range(len(corpus))]

    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:k]
