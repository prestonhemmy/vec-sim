"""
Jaccard Similarity Implementation

Jaccard similarity measures the overlap between two sets, defined as the size 
of the intersection divided by the size of the union. It's particularly useful 
for comparing tokenized documents where exact word matching matters.

Range: [0, 1] where 1 indicates identical sets
"""

from typing import List, Set


def jaccard_similarity(source: List[str], target: List[str]) -> float:
    """
    Calculates the Jaccard similarity between two token lists.

    The Jaccard index is defined as:
        J(A, B) = |A ∩ B| / |A ∪ B|

    Args:
        source: First document as a list of tokens
        target: Second document as a list of tokens

    Returns:
        A similarity score between 0.0 and 1.0

    Example:
        >>> jaccard_similarity(['hello', 'world'], ['hello', 'there'])
        0.3333333333333333
        >>> jaccard_similarity(['a', 'b', 'c'], ['a', 'b', 'c'])
        1.0
        >>> jaccard_similarity(['a', 'b'], ['c', 'd'])
        0.0
    """
    source_set: Set[str] = set(source)
    target_set: Set[str] = set(target)

    intersection = source_set.intersection(target_set)
    union = source_set.union(target_set)

    return len(intersection) / len(union) if union else 0


def jaccard_distance(source: List[str], target: List[str]) -> float:
    """
    Calculates the Jaccard distance between two token lists.

    The Jaccard distance is defined as: (1 - similarity)

    Args:
        source: First document as a list of tokens
        target: Second document as a list of tokens

    Returns:
        A similarity score between 0.0 and 1.0
    """
    return 1.0 - jaccard_similarity(source, target)


def find_most_similar_jaccard(query: List[str], corpus: List[List[str]]) -> tuple[int, float]:
    """
    Find the most similar document in a corpus using Jaccard similarity.

    Args:
        query: Query document as a list of tokens
        corpus: List of documents, each as a list of tokens

    Returns:
        Tuple of (index of most similar document, similarity score)

    Raises:
        ValueError if corpus is empty
    """
    if not corpus:
        raise ValueError('corpus is empty')

    best_index, best_score = 0, 0.0

    for i, doc in enumerate(corpus):
        score = jaccard_similarity(query, doc)

        if score > best_score:
            best_score = score
            best_index = i

    return best_index, best_score
