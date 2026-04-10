"""
TF-IDF Vectorization

Term Frequency-Inverse Document Frequency (TF-IDF) is a classical approach
for converting text documents into numerical vectors. It weights terms by
their frequency in a document, normalized by their frequency across the corpus.

Advantages:
- Fast and lightweight
- No external models required
- Interpretable features

Limitations:
- No semantic understanding
- Vocabulary-dependent
- Sparse representations
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Optional, Union


class TfidfEmbedder:
    """
    TF-IDF based text embedding generator.

    This class wraps sklearn's TfidfVectorizer to provide a consistent
    interface with other embedding methods in this library.

    Examples:
        >>> embedder = TfidfEmbedder()
        >>> embedder.fit(["hello world", "goodbye world"])
        >>> vec = embedder.embed("hello there", sparse=True)
    """

    def __init__(self, max_feat: Optional[int] = None, ngram_range: tuple = (1, 1),
                 min_df: Union[int, float] = 1, max_df: Union[int, float] = 1.0, **kwargs):
        """
        Initialize the TF-IDF embedder.

        Args:
            max_feat: Maximum number of features (vocabulary size)
            ngram_range: Tuple of ngrams to extract (min_ngram, max_ngram)
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            **kwargs: Additional keyword arguments passed to sklearn.TfidfVectorizer
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_feat,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            **kwargs
        )
        self._is_fitted = False

    def fit(self, documents: List[str]) -> "TfidfEmbedder":
        """
        Fit the vectorizer on a corpus of documents.

        Args:
            documents: List of documents

        Returns:
            self (for method chaining)
        """
        self.vectorizer.fit(documents)
        self._is_fitted = True
        return self

    def embed(self, text: str, sparse: bool = False) -> Union[np.ndarray, csr_matrix]:
        """
        Generate TF-IDF embedding for a single document.

        Args:
            text: Input text document
            sparse: If true, return sparse matrix

        Returns:
            1D numpy array of shape (1, n_features) if sparse is False

            Compressed row matrix otherwise

        Raises:
            RuntimeError: If vectorizer is not fitted
        """
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before embedding")

        sparse_matrix = self.vectorizer.transform([text])

        if sparse:
            return sparse_matrix

        return sparse_matrix.toarray().flatten()

    def embed_batch(self, documents: List[str], sparse: bool = False) -> Union[np.ndarray, csr_matrix]:
        """
        Generate TF-IDF embedding for multiple documents.

        Args:
            documents: List of text documents
            sparse: If true, return sparse matrix

        Returns:
            2D numpy array of shape (n_documents, n_features) if sparse is False

            Compressed row matrix otherwise

        Raises:
            RuntimeError: If vectorizer is not fitted
        """
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before embedding")

        sparse_matrix = self.vectorizer.transform(documents)

        if sparse:
            return sparse_matrix

        return sparse_matrix.toarray()

    def fit_embed(self, documents: List[str], sparse: bool = False) -> Union[np.ndarray, csr_matrix]:
        """
        Fit vectorizer and return embeddings in one step.

        Args:
            documents: List of text documents
            sparse: If true, return sparse matrix

        Returns:
            2D numpy array of shape (n_documents, n_features) if sparse is False

            Compressed row matrix otherwise

        """
        self._is_fitted = True
        sparse_matrix = self.vectorizer.fit_transform(documents)

        if sparse:
            return sparse_matrix

        return sparse_matrix.toarray()

    @property
    def vocabulary(self) -> dict:
        """Get the vocabulary mapping (term -> index)."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted")

        return self.vectorizer.vocabulary_

    @property
    def feature_names(self) -> List[str]:
        """Get the list of feature names (terms)."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted")

        return self.vectorizer.get_feature_names_out().tolist()

    @property
    def embedding_dim(self) -> int:
        """Get the dimensionality of embeddings."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted")

        return len(self.vectorizer.vocabulary_)
