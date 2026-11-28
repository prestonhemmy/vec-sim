"""Tests for BM25Index: hand-computed values on a toy corpus and parity with bm25s."""

import bm25s
import math
import numpy as np
import pytest

from src.retrieval.bm25 import BM25Index


# Test Driven Development Tests

CORPUS = [
    ["search", "engine"],                                     # d0
    ["search", "search", "search", "rank"],                   # d1
    ["rank", "index", "search", "engine", "fast", "lexical"], # d2
]

""""
d0: len=2,
d1: len=4, tf(search) = 3, tf(rank) = 1
d2: len=6, tf(rank) = tf(index) = tf(search)
         = tf(engine) = tf(fast) = tf(lexical) = 1
    N = 3, avg doc len = avgdl = 4
    df(t) = |{di in D : t in d}|
    df(search) = |{d0, d1, d2}| = 3, df(engine) = 2, df(rank) = 2
    df(index) = df(fast) = df(lexical) = 1

    idf(t) = ln[ 1 + (N - df(t) + 0.5) / (df(t) + 0.5) ]
    idf(search) = 0.133531, idf(engine) = idf(rank) = 0.470004
    idf(index) = idf(fast) = idf(lexical) = 0.980829

    K = k1 * (1 - b + b * |D| / avgdl), where k1=1.2, b=0.75, D ~ len of doc D in tokens.
    Consider the query terms Q=["search", "engine"].
      score(d) = ∑ score(d, q)
          score(d, q) = IDF(q) * TF(q, d) / (TF(q, d) + K)
d0: |D|=2 -> K = 0.75 -> score(d0, search) =
                             = idf(search) * tf(search) / ( tf(search) + K )
                                           = 0.076304
                         score(d0, engine) = 0.268574
                                              ∑ = 0.344877     (wins, best score)
d1: |D|=4 -> K = 1.2  -> score(d1, search) = 0.095380
                         score(d1, engine) = 0 (tf=0)
                                              ∑ = 0.095380     (worst score)
d2: |D|=6 -> K = 1.65 -> score(d2, search) = 0.050389
                         score(d2, engine) = 0.177360
                                              ∑ = 0.227749

    If k1=1.2 and b = 0, then K = 1.2 for all |D|
d0: score(d0, search) = 0.060696
    score(d0, engine) = 0.213638
                          ∑ = 0.274334
d1: score(d1, search) = 0.095380
    score(d1, engine) = 0 (tf=0)
                          ∑ = 0.095380
d2:   <same as d0>   ->   ∑ = 0.274334    (ties d0 since doc length normalization b=0)
"""

@pytest.fixture
def index():
    return BM25Index(k1=1.2, b=0.75).fit(CORPUS)

def test_fit_returns_self(index):
    assert index.fit(CORPUS) is index

def test_get_scores_before_fit_raises():
    with pytest.raises(RuntimeError):
        BM25Index().get_scores(["search", "engine"])

def test_idf_values(index):
    vocab = index.vocabulary
    assert index.idf[vocab["search"]] == pytest.approx(math.log(8 / 7))  # df=3
    assert index.idf[vocab["engine"]] == pytest.approx(math.log(8 / 5))  # df=2
    assert index.idf[vocab["index"]] == pytest.approx(math.log(8 / 3))   # df=1

def test_scores_match_hand_computed(index):
    scores = index.get_scores(["search", "engine"])
    assert scores.shape == (3,)
    assert scores == pytest.approx([0.344877, 0.095380, 0.227749], abs=1e-6)

def test_search_order(index):
    docs = index.search(["search", "engine"], k=3)
    assert [d for d, _ in docs] == [0, 2, 1]

def test_b_zero_ignores_length():
    scores = BM25Index(b=0).fit(CORPUS).get_scores(["search", "engine"])
    assert scores[0] == pytest.approx(scores[2])

def test_saturation(index):
    scores = index.get_scores(["search"])
    assert scores[0] < scores[1] < 3 * scores[0]

# bm25s Conformance Tests

@pytest.mark.parametrize("query", [
    ["search", "engine"],
    ["rank", "index"],
    ["search", "search"],    # repeated term -> only counts once per occurrence (both)
    ["lexical", "unknown"],  # out-of-vocab term -> both ignore it
])
def test_matches_bm25s(index, query):
    ref = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    ref.index(CORPUS, show_progress=False)
    expected = ref.get_scores(query)
    actual = index.get_scores(query)

    assert actual == pytest.approx(expected, abs=1e-6)
    assert np.array_equal(np.argsort(-actual, kind="stable"),
                          np.argsort(-expected, kind="stable"))

def test_unknown_and_empty_queries(index):
    assert index.get_scores(["unknown"]).tolist() == [0.0, 0.0, 0.0]
    assert index.get_scores([]).tolist() == [0.0, 0.0, 0.0]
    assert index.search(["unknown"]) == []