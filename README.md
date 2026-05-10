# VecSim

A modular Python toolkit that extends text similarity computation into a full retrieval-augmented generation (RAG) 
pipeline. Compare classical and neural approaches to semantic similarity, index documents with FAISS, and query them 
through an LLM-backed conversational agent.


## Highlights

- **Similarity Metrics** — Jaccard and cosine similarity
- **Embedding Methods** — TF-IDF (with scipy sparse support), BERT, Sentence-BERT
- **Vector Store** — FAISS-backed indexing with flat (exact) and IVF (approximate) search
- **RAG Pipeline** — LangChain retrieval chain with conversational agent via LangGraph
- **Batch Processing** — Dask-parallelized embedding for large corpora
- **Benchmarking** — Compare methods on accuracy and throughput


## Quick Start

### Similarity Search

```python
from vecsim import cosine_similarity, SBertEmbedder

# Initialize embedder
embedder = SBertEmbedder()

# Embed and compare
vec1 = embedder.embed("Machine learning is fascinating")
vec2 = embedder.embed("NLP and deep learning are interesting")

print(cosine_similarity(vec1, vec2))  # ~0.57
```

### RAG Pipeline

```python
from vecsim import SBertEmbedder, FaissStore, VecSimRetriever, build_rag_chain, batch_embed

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
```

For RAG features, create a `.env` file with your LLM API key (see `.env.example`).


## Architecture

```
vecsim/
├── src/
│   ├── similarity/          # Distance & similarity metrics
│   │   ├── jaccard.py
│   │   └── cosine.py
│   ├── embeddings/          # Text vectorization
│   │   ├── tfidf.py         # TF-IDF with scipy sparse support
│   │   ├── bert.py          # BERT contextual embeddings
│   │   └── sbert.py         # Sentence-BERT embeddings
│   ├── preprocessing/       # Text normalization
│   │   ├── tokenizer.py
│   │   └── lemmatizer.py
│   ├── vectorstore/         # FAISS index management
│   │   └── faiss_store.py
│   ├── rag/                 # Retrieval-augmented generation
│   │   ├── chain.py         # LangChain retrieval QA chain
│   │   └── agent.py         # Conversational agent with LangGraph
│   └── processing/          # Parallel batch operations
│       └── batch_embed.py   # Dask-accelerated embedding
├── notebooks/
│   ├── similarity_comparison.ipynb
│   └── rag_demo.ipynb       # Interactive RAG walkthrough
├── examples/
│   ├── document_search.py
│   └── rag_search.py        # RAG CLI with interactive mode
├── .env.example
├── requirements.txt
└── README.md
```


## Usage

### Embedding Methods

```python
from vecsim.embeddings import TfidfEmbedder, SBertEmbedder

# TF-IDF (sparse or dense output)
tfidf = TfidfEmbedder()
tfidf.fit(["document one", "document two", "document three"])
sparse_vec = tfidf.embed("new document", sparse=True)   # scipy csr_matrix
dense_vec = tfidf.embed("new document")                 # numpy array

# SBERT (pre-trained, ready to use)
sbert = SBertEmbedder()
embedding = sbert.embed("Any text here")  # Shape: (384,)
```

### Vector Store

```python
from vecsim import FaissStore, SBertEmbedder, batch_embed

sbert = SBertEmbedder()
texts = ["Python is great for data science", "FAISS enables fast search"]
docs = [{"text": t, "source": "example"} for t in texts]

embeddings = batch_embed(texts, sbert.embed)
store = FaissStore(dimension=384)
store.add(embeddings, docs)

results = store.search(sbert.embed("vector search"), k=2)
# [{"document": {"text": "FAISS enables fast search", ...}, "score": 0.97, "index": 1}]

store.save("./my_index")
store = FaissStore.load("./my_index")
```

### Conversational Agent

```python
from vecsim import ConversationalRAGAgent, VecSimRetriever

agent = ConversationalRAGAgent(
    retriever=VecSimRetriever(store=store, embed_fn=sbert.embed),
    max_history=5,
)

agent.chat("How does FAISS speed up search?")
agent.chat("What parameter controls its accuracy?")  # follows up with context
agent.reset()
```

### CLI

```bash
python examples/rag_search.py "How does FAISS work?"
python examples/rag_search.py --interactive
```


## Benchmarks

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

---

<div align="center">
    <img src="assets/category_separation.png" width="600" alt="Category Separation">
</div>

---

*Accuracy on paraphrase detection task

### Method Selection Guide

| Method  | Speed   | Semantic Understanding | Best For                           |
|---------|---------|------------------------|------------------------------------|
| Jaccard | Fastest | None                   | Duplicate detection, exact overlap |
| TF-IDF  | Fast    | Keyword-level          | Large corpora, keyword search      |
| BERT    | Slow    | High                   | General NLP tasks                  |
| SBERT   | Medium  | High                   | Semantic search, document ranking  |


## Author

**Preston Hemmy**

GitHub: [@prestonhemmy](https://github.com/prestonhemmy)

LinkedIn: [Preston Hemmy](https://linkedin.com/in/prestonhemmy)