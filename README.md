# VecSim

A modular Python toolkit for text similarity and retrieval, extended into a full retrieval-augmented generation (RAG)
pipeline. Compare lexical (BM25, TF-IDF) and neural (BERT, SBERT) approaches, index documents with FAISS, and query
them through an LLM-backed conversational agent.


## Highlights

- **Similarity Metrics** — Jaccard and cosine similarity
- **Embedding Methods** — TF-IDF (with scipy sparse support), BERT, Sentence-BERT
- **Lexical Retrieval** — Okapi BM25 (Lucene variant) with precomputed sparse scoring, validated against bm25s
- **Vector Store** — FAISS-backed indexing with flat (exact) and IVF (approximate) search
- **RAG Pipeline** — LangChain retrieval chain with conversational agent via LangGraph
- **Batch Processing** — Dask-parallelized embedding for large corpora
- **Evaluation** — Separation and throughput on sentence pairs; Recall@3 and MRR for lexical vs dense retrieval


## Quick Start

### Similarity Search

```python
from src import cosine_similarity, SBertEmbedder

embedder = SBertEmbedder()

vec1 = embedder.embed("Machine learning is fascinating")
vec2 = embedder.embed("NLP and deep learning are interesting")

print(cosine_similarity(vec1, vec2))  # ~0.57
```

### RAG Pipeline

```python
from src import SBertEmbedder, FaissStore, VecSimRetriever, build_rag_chain, batch_embed

sbert = SBertEmbedder()
documents = [
    {"text": "FAISS enables fast vector similarity search", "source": "docs"},
    {"text": "RAG grounds LLM responses in retrieved context", "source": "docs"},
]

# Embed and index
embeddings = batch_embed([d["text"] for d in documents], sbert.embed)
store = FaissStore(dimension=384)
store.add(embeddings, documents)

# Build and invoke RAG chain
chain = build_rag_chain(VecSimRetriever(store=store, embed_fn=sbert.embed))
print(chain.invoke("How does RAG work?"))
```


## Installation

```bash
# Clone repository
git clone https://github.com/prestonhemmy/vecsim.git
cd vecsim

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Run tests (BM25 unit tests + bm25s parity)
pytest
```

For RAG features, create a `.env` file with your LLM API key (see `.env.example`).


## Architecture

```
vecsim/
├── src/
│   ├── preprocessing/       # Text normalization
│   │   ├── tokenizer.py
│   │   └── lemmatizer.py
│   ├── similarity/          # Distance & similarity metrics
│   │   ├── jaccard.py
│   │   └── cosine.py
│   ├── embeddings/          # Text vectorization
│   │   ├── tfidf.py         # TF-IDF with scipy sparse support
│   │   ├── bert.py          # BERT contextual embeddings
│   │   └── sbert.py         # Sentence-BERT embeddings
│   ├── processing/          # Parallel batch operations
│   │   └── batch_embed.py   # Dask-accelerated embedding
│   ├── retrieval/           # Lexical ranking
│   │   └── bm25.py          # Okapi BM25, sparse precomputed weights
│   ├── rag/                 # Retrieval-augmented generation
│   │   ├── chain.py         # LangChain retrieval QA chain
│   │   └── agent.py         # Conversational agent with LangGraph
│   └── vectorstore/         # FAISS index management
│       └── faiss_store.py
├── examples/                # CLI demos
│   ├── document_search.py   # BM25 / TF-IDF / SBERT search demo and --eval
│   └── rag_search.py
├── notebooks/
│   ├── similarity_comparison.ipynb
│   └── rag_demo.ipynb
├── tests/
│   └── test_bm25.py
├── .env.example
├── requirements.txt
└── README.md
```


## Usage

### Embedding Methods

```python
from src.embeddings import TfidfEmbedder, SBertEmbedder

# TF-IDF (sparse or dense output)
tfidf = TfidfEmbedder()
tfidf.fit(["document one", "document two", "document three"])
sparse_vec = tfidf.embed("new document", sparse=True)   # scipy csr_matrix
dense_vec = tfidf.embed("new document")                 # numpy array

# SBERT (pre-trained, ready to use)
sbert = SBertEmbedder()
embedding = sbert.embed("Any text here")  # Shape: (384,)
```

**Design notes**
- `sparse=True` returns a CSR vector that stores only non-zero weights, so memory grows with the terms a document
  uses rather than with the vocabulary size.
- BERT's contextual token embeddings aren't trained to make whole sentences comparable, so pooled BERT vectors
  separate paraphrases *worse* than TF-IDF (0.336 vs 0.407, see [Evaluation](#evaluation)). SBERT fine-tunes the
  encoder on sentence pairs, which is what makes cosine similarity between its embeddings meaningful.
- The default model, `all-MiniLM-L6-v2` (384-dim), runs at 2.5× MPNet's throughput and loses only 0.02 separation.

### BM25 Retrieval

```python
from src import TextPreprocessor
from src.retrieval import BM25Index

# Documents and queries must go through the same preprocessor
pre = TextPreprocessor(remove_stop=True)
index = BM25Index(k1=1.2, b=0.75).fit([pre.process(d) for d in documents])
index.search(pre.process("neural network frameworks"), k=3)   # [(doc_id, score), ...]
```

```text
score(D, Q) = Σ IDF(q) · tf(q, D) / (tf(q, D) + k1 · (1 − b + b · |D| / avgdl))
IDF(q)      = ln(1 + (N − df + 0.5) / (df + 0.5))
```

**Design notes**
- This is the Lucene variant, so IDF is never negative. The `(k1 + 1)` numerator factor is dropped, as in Lucene 8+
  and bm25s. It scales every score equally, so rankings don't change.
- `k1` sets term-frequency saturation: each repeat of a term adds less score than the last. `b` sets length
  normalization: 0 ignores document length, and 1 fully normalizes it against the average.
- Weights are precomputed at fit time into a sparse CSC matrix (docs × terms), so each column is a term's posting
  list. A query only reads its terms' posting lists, which costs O(Σ df).
- Validation: unit tests check hand-computed scores on a toy corpus, and a parity test matches `bm25s`
  (`method="lucene"`) within 1e-6 with identical rankings.

### Vector Store

```python
from src import SBertEmbedder, batch_embed
from src.vectorstore import FaissStore

sbert = SBertEmbedder()
texts = ["Python is great for data science", "FAISS enables fast search"]
docs = [{"text": t, "source": "example"} for t in texts]

embeddings = batch_embed(texts, sbert.embed)
store = FaissStore(dimension=384)
store.add(embeddings, docs)

results = store.search(sbert.embed("vector search"), k=2)
# score is an L2 distance: lower = closer
# [{"document": {"text": "FAISS enables fast search", ...}, "score": 0.97, "index": 1}]

store.save("./my_index")
store = FaissStore.load("./my_index")
```

**Design notes**
- A flat index compares the query with every vector: exact, but linear in corpus size. An IVF index clusters vectors
  into cells and searches only the cells nearest the query, trading a little recall for much less work per query.
- `search` returns L2 distances (lower is better), while BM25 and cosine scores are higher-is-better and on
  different scales. Combining methods therefore has to fuse ranks (e.g. RRF), never add raw scores.
- Documents are stored next to their vectors, so results come back with their text and source attached.

### Conversational Agent

```python
from src.rag import ConversationalRAGAgent, VecSimRetriever

agent = ConversationalRAGAgent(
    retriever=VecSimRetriever(store=store, embed_fn=sbert.embed),
    max_history=5,
)

agent.chat("How does FAISS speed up search?")
agent.chat("What parameter controls its accuracy?")  # follows up with context
agent.reset()
```

**Design notes**
- `VecSimRetriever` subclasses LangChain's `BaseRetriever`, so the FAISS store plugs into any LangChain chain.
  Swapping the embedding model means passing a different `embed_fn`.
- RAG grounds answers in retrieved documents instead of the LLM's own memory, so answers can only be as good as
  what retrieval returns.
- The LangGraph agent keeps the last `max_history` turns. Follow-ups like "...its accuracy?" resolve against earlier
  answers, and the prompt size stays bounded.
- Retrieval is dense-only today. Queries that hinge on exact terms (IDs, error codes, jargon) are where a BM25 tool
  would help (see [Roadmap](#roadmap)).

### CLI

```bash
python examples/document_search.py          # BM25 / TF-IDF / SBERT side by side
python examples/document_search.py --eval   # Recall@3 and MRR on labeled queries
python examples/rag_search.py "How does FAISS work?"
python examples/rag_search.py --interactive
```


## Evaluation

### Sentence Similarity

---

<div align="center">
    <img src="assets/separation_vs_throughput.png" width="600" alt="Semantic Separation vs Throughput">
</div>

---

Run the comparison notebook to see performance on your hardware:

```bash
cd notebooks
jupyter notebook similarity_comparison.ipynb
```

Typical results (sentence pairs):

| Method         | Separation | Throughput (sent/s) |
|----------------|------------|---------------------|
| SBERT (MPNet)  | 0.886      | 906                 |
| SBERT (MiniLM) | 0.866      | 2,312               |
| TF-IDF         | 0.407      | 133,730             |
| BERT           | 0.336      | 521                 |
| Jaccard        | 0.241      | 334,158             |

*Separation* measures how far apart a method's scores are for paraphrase pairs vs unrelated pairs (higher is
better); see the notebook for the exact definition.

---

<div align="center">
    <img src="assets/category_separation.png" width="600" alt="Category Separation">
</div>

---

### Retrieval: Lexical vs Dense

```bash
python examples/document_search.py --eval
```

| Method | Exact-term R@3 | Exact-term MRR | Paraphrase R@3 | Paraphrase MRR |
|--------|----------------|----------------|----------------|----------------|
| BM25   | 1.000          | 1.000          | 0.500          | 0.500          |
| TF-IDF | 1.000          | 1.000          | 0.500          | 0.467          |
| SBERT  | 1.000          | 1.000          | 1.000          | 1.000          |

All three methods rank the relevant document first on every exact-term query. On paraphrases, SBERT stays
perfect, while both lexical methods drop to 0.5 Recall@3 because they can only match words the query shares
with the document. BM25's small MRR edge over TF-IDF (0.500 vs 0.467) comes from one query ranked one place higher.

> 10 hand-labeled queries over 10 short documents of similar length, so `b` has little effect and IDF is coarse.
> This demonstrates behavior; it is not a benchmark.

### Method Selection Guide

| Method  | Speed   | Semantic Understanding | Best For                                                  |
|---------|---------|------------------------|-----------------------------------------------------------|
| Jaccard | Fastest | None                   | Duplicate detection, exact overlap                        |
| TF-IDF  | Fast    | Keyword-level          | Large corpora, keyword search                             |
| BM25    | Fast    | None (lexical)         | Exact terms, IDs, error codes, jargon; hybrid first stage |
| BERT    | Slow    | High                   | General NLP tasks                                         |
| SBERT   | Medium  | High                   | Semantic search, document ranking                         |


[//]: # (## Planned)

[//]: # (- **Hybrid retrieval:** fuse BM25 and SBERT rankings with Reciprocal Rank Fusion &#40;k = 60&#41;)
[//]: # (- **Benchmark:** BEIR SciFact nDCG@10 for BM25, SBERT and the hybrid)
[//]: # (- **Agentic retrieval:** expose BM25 as a LangChain retriever and let the agent route between lexical and semantic search)


## Author

**Preston Hemmy**

GitHub: [@prestonhemmy](https://github.com/prestonhemmy)

LinkedIn: [Preston Hemmy](https://linkedin.com/in/prestonhemmy)