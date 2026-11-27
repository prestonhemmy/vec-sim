"""
BM25 Retrieval

Okapi BM25 is a lexical ranking function that scores documents against a
query by summing, over the query terms, each term's inverse document
frequency weighted by a term-frequency component that saturates (k1) and
is normalized by document length (b).

Variant (Lucene / Elasticsearch):
    score(D, Q) = sum_i IDF(qi) * f(qi, D) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))
    IDF(qi)     = ln(1 + (N - df(qi) + 0.5) / (df(qi) + 0.5))

- IDF is never negative, unlike classic Okapi IDF
- The (k1 + 1) numerator factor is omitted (matches Lucene 8+ and bm25s);
  it scales every score equally and does not change rankings

Implementation:
    Scores are precomputed eagerly at fit time into a sparse
    (n_docs x n_terms) matrix of per-(document, term) BM25 weights (the
    BM25S approach). A query is scored by summing the columns of its
    term ids.

Advantages:
- Strong zero-shot baseline; no training or external models required
- Excels on exact terms: identifiers, error codes, rare words, jargon
- Interpretable: scores decompose into per-term contributions

Limitations:
- No semantic understanding (misses paraphrases and synonyms)
- Scores are unbounded and comparable only within a single query
- k1 and b are fixed at fit time; changing them or adding documents
  requires refitting
"""
from typing import List, Self, Tuple
from scipy.sparse import csr_array
import numpy as np



class BM25Index:
    """
    Okapi BM25 index over pre-tokenized documents.

    Tokenization is the caller's responsibility: documents and queries
    must be processed with the same analyzer (e.g. TextPreprocessor).

    Query handling:
    - Out-of-vocabulary query terms are ignored
    - Repeated query terms are counted once per occurrence
    - An empty or entirely out-of-vocabulary query scores all zeros

    Example:
        >>> index = BM25Index(k1=1.2, b=0.75)
        >>> index.fit([["search", "engine"], ["search", "search", "search", "rank"]])
        >>> index.search(["search", "engine"], k=1)
        [(0, 0.3449...)]
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        """
        Initialize the BM25 index.

        Args:
            k1: Term-frequency saturation (>= 0). Higher values let repeated
                terms keep adding score for longer
            b: Length normalization in [0, 1]. 0 ignores document length,
               1 fully normalizes by length relative to avgdl

        Raises:
            ValueError: If k1 < 0 or b is outside [0, 1]
        """
        if k1 < 0 or not (0 <= b <= 1):
            raise ValueError("BM25Index requires k1 >= 0 and 0 <= b <= 1")

        self.k1 = k1
        self.b = b
        self._vocab = {}               # k: term -> v: term_id, ordered by first seen when
                                       # parsing term in doc, doc in terms
        self._n_docs = 0
        self._doc_lens = None
        self._avg_doc_len = 0

        self._idf = None               # array indexed by term_id
        self._weights = None           # matrix of weights for each doc-term pair;
                                       # shape (n_docs, n_terms)
        self._is_fitted = False

    def fit(self, corpus_tokens: List[List[str]]) -> Self:
        """
        Build the vocabulary and precompute BM25 weights for a corpus.

        Args:
            corpus_tokens: List of documents, each a list of tokens

        Returns:
            self (for method chaining)

        Raises:
            ValueError: If the corpus is empty or contains no tokens
            TypeError: If a document is a string rather than a token list
        """
        if not corpus_tokens:
            raise ValueError("corpus must contain at least one document")

        if not all(isinstance(doc, list) for doc in corpus_tokens):
            raise TypeError("documents in corpus_tokens must be lists of string tokens")

        if all(not doc for doc in corpus_tokens):
            raise ValueError("corpus must contain at least one token")

        # build the vocab and matrix coords in one pass
        vocab, rows, cols, doc_lens = {}, [], [], []
        for i, doc in enumerate(corpus_tokens):
            for term in doc:
                term_id = vocab.setdefault(term, len(vocab))
                rows.append(i)
                cols.append(term_id)

            doc_lens.append(len(doc))

        # term frequency
        n_docs = len(corpus_tokens)
        tf = csr_array((
            np.ones(len(rows)), (rows, cols)),
            shape=(n_docs, len(vocab))
        )

        # document frequency and Lucene IDF
        df = np.diff(tf.tocsc().indptr)                             # shape: (n_terms,)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))            # indexed by term_id

        doc_lens = np.array(doc_lens, dtype=np.float64)             # shape: (n_docs,)
        avg_doc_len = np.mean(doc_lens)

        # turn each tf into a BM25 weight, touching only stored entries
        row_ids = np.repeat(np.arange(n_docs), np.diff(tf.indptr))  # shape: (∑n_unique_terms for each doc in n_docs,)
        K = self.k1 * (1 - self.b + self.b * doc_lens[row_ids] / avg_doc_len)
        w = idf[tf.indices] * tf.data / (tf.data + K)
        weights = csr_array(
            (w, tf.indices, tf.indptr),
            shape=tf.shape                                          # shape: (n_docs, n_terms)
        ).tocsc()                                                   # shape: (∑n_unique_terms for each doc in n_docs,)

        self._vocab = vocab
        self._n_docs = n_docs
        self._doc_lens = doc_lens
        self._avg_doc_len = avg_doc_len
        self._idf = idf
        self._weights = weights
        self._is_fitted = True

        return self

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        """
        Compute the BM25 score of every indexed document for a query.

        Args:
            query_tokens: Tokenized query

        Returns:
            1D numpy array of shape (n_docs,), indexed by document id
            (position in the fitted corpus)

        Raises:
            RuntimeError: If the index is not fitted
            TypeError: If query_tokens is a string rather than a token list
        """
        if not self._is_fitted:
            raise RuntimeError("BM25Index must be fitted before searching")

        if (not isinstance(query_tokens, list)
            or not all(isinstance(t, str) for t in query_tokens)):
            raise TypeError("query_tokens must be a list of strings")

        # column slice weights and sum across doc rows
        return self._weights[
            :,
            [self._vocab[term] for term in query_tokens if term in self._vocab]
        ].sum(axis=1)

    def search(self, query_tokens: List[str], k: int = 10) -> List[Tuple[int, float]]:
        """
        Retrieve the top-k documents for a query.

        Documents with a score of zero (no matching terms) are excluded.
        Ties are broken by ascending document id.

        Args:
            query_tokens: Tokenized query
            k: Maximum number of results to return

        Returns:
            List of (doc_id, score) tuples sorted by score descending

        Raises:
            RuntimeError: If the index is not fitted
            TypeError: If query_tokens is a string rather than a token list
            ValueError: If k <= 0
        """
        if not self._is_fitted:
            raise RuntimeError("BM25Index must be fitted before searching")

        if (not isinstance(query_tokens, list)
            or not all(isinstance(t, str) for t in query_tokens)):
            raise TypeError("query_tokens must be a list of strings")

        if k <= 0:
            raise ValueError("BM25Index.search requires k > 0")

        k = min(k, self._n_docs)
        scores = self.get_scores(query_tokens)

        kth_score_idx = np.argpartition(-scores, k - 1)[k - 1]
        cutoff = scores[kth_score_idx] # include >k when (kth + 1, ...) scores tie the kth score

        candidate_indices = np.flatnonzero((scores >= cutoff) & (scores > 0))  # doc ids

        # sort scores by score desc., tiebreak on doc id asc.; cap to k
        sorted_ = np.lexsort((candidate_indices, -scores[candidate_indices]))[:k]
        top_k_docs = candidate_indices[sorted_]

        return list(zip(top_k_docs.tolist(), scores[top_k_docs].tolist()))

    @property
    def n_docs(self) -> int:
        """Get the number of documents in the corpus"""
        if not self._is_fitted:
            raise RuntimeError("BM25Index must be fitted before accessing number of documents")

        return self._n_docs

    @property
    def vocabulary(self) -> dict:
        """Get the vocabulary mapping (term -> term id)"""
        if not self._is_fitted:
            raise RuntimeError("BM25Index must be fitted before accessing corpus vocabulary")

        return self._vocab

    @property
    def idf(self) -> np.ndarray:
        """Get the idf vector (indexed by term id)"""
        if not self._is_fitted:
            raise RuntimeError("BM25Index must be fitted before accessing IDF values")

        return self._idf
