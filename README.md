# VecSim

A modular Python toolkit for text similarity computation and benchmarking. Compare classical and neural approaches to semantic similarity with a clean, extensible API.


## Features

- **Similarity Metrics**: Jaccard and cosine similarity
- **Embedding Methods**: TF-IDF, BERT, Sentence-BERT
- **Text Preprocessing**: Tokenization, lemmatization, stopword removal
- **Benchmarking Tools**: Compare methods on accuracy and speed
- **Clean API**: Consistent interfaces across all methods


## Quick Start

```python
from vecsim import cosine_similarity, SBertEmbedder

# Initialize embedder
embedder = SBertEmbedder()

# Embed and compare
vec1 = embedder.embed("Machine learning is fascinating")
vec2 = embedder.embed("NLP and deep learning are interesting")

similarity = cosine_similarity(vec1, vec2)
print(f"Similarity: {similarity:.3f}")  # ~0.57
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


## Architecture

```
vecsim/
├── src/
│   ├── similarity/          # Distance & similarity metrics
│   │   ├── jaccard.py       # Set-based similarity
│   │   └── cosine.py        # Vector-based similarity
│   ├── embeddings/          # Text vectorization
│   │   ├── tfidf.py         # Classical sparse embeddings
│   │   ├── bert.py          # BERT contextual embeddings
│   │   └── sbert.py         # Sentence-BERT embeddings
│   └── preprocessing/       # Text normalization
│       ├── tokenizer.py     # Tokenization utilities
│       └── lemmatizer.py    # Lemmatization & preprocessing
├── notebooks/
│   └── similarity_comparison.ipynb
└── examples/
    └── document_search.py
```


## Usage Examples

### Similarity Metrics

```python
from vecsim.similarity import jaccard_similarity, cosine_similarity

# Jaccard (set-based)
tokens1 = ["hello", "world", "test"]
tokens2 = ["hello", "there", "test"]
jaccard_similarity(tokens1, tokens2)  # 0.5

# Cosine (vector-based)
import numpy as np
vec1 = np.array([1, 2, 3])
vec2 = np.array([1, 2, 4])
cosine_similarity(vec1, vec2)  # ~0.99
```

### Text Embeddings

```python
from vecsim.embeddings import TfidfEmbedder, SBertEmbedder

# TF-IDF (requires fitting on corpus)
tfidf = TfidfEmbedder()
corpus = ["document one", "document two", "document three"]
vectors = tfidf.fit_embed(corpus)

# Query embedding
query_vec = tfidf.embed("new document")

# SBERT (pre-trained, ready to use)
sbert = SBertEmbedder()
embedding = sbert.embed("Any text here")  # Shape: (384,)

# Batch processing
embeddings = sbert.embed_batch(["text 1", "text 2", "text 3"])
```

### Preprocessing Pipeline

```python
from vecsim.preprocessing import TextPreprocessor

preprocessor = TextPreprocessor(
    lowercase=True,
    remove_punct=True,
    remove_stop=True,
    lemmatize=True
)

text = "The cats are running quickly!"
tokens = preprocessor.process(text)  # ['cat', 'run', 'quickly']
# or
tokens = preprocessor(text)

# For TF-IDF (needs string output)
processed_string = preprocessor.process_to_string(text)  # "cat run quickly"
```

### Document Search

```python
from vecsim.embeddings import SBertEmbedder
from vecsim.similarity import top_k_similar

# Build search index
embedder = SBertEmbedder()
documents = [
    "Python is great for data science",
    "JavaScript powers the web",
    "Machine learning transforms industries",
]
doc_vectors = embedder.embed_batch(documents)

# Search
query = "What programming language for AI?"
query_vec = embedder.embed(query)

results = top_k_similar(query_vec, doc_vectors, k=2)
for idx, score in results:
    print(f"(Score: {score:.3f}) - \"{documents[idx]}\"") 
        # (Score: 0.404) - "Python is great for data science"
        # (Score: 0.201) - "Machine learning transforms industries"
```


## Method Comparison

| Method | Dimensions | Speed | Semantic Understanding | Best For |
|--------|------------|-------|----------------------|----------|
| Jaccard | N/A | Fastest | None | Exact matching |
| TF-IDF | Variable | Fast | Keyword-level | Large corpora, keyword search |
| BERT | 768 | Slow | High | General NLP tasks |
| SBERT | 384/768 | Medium | High | Similarity search, ranking |

### When to Use What

- **Jaccard**: Duplicate detection, exact overlap measurement
- **TF-IDF**: When you have limited compute, large document collections, or need interpretable features
- **SBERT**: Semantic search, document ranking, clustering by meaning


## Benchmarks

Run the comparison notebook to see performance on your hardware:

```bash
cd notebooks
jupyter notebook similarity_comparison.ipynb
```

Typical results (sentence pairs):

| Method | Separation | Throughput (sent/s) |
|--------|------------|---------------------|
| SBERT (MPNet)  | 0.886 | 906 |
| SBERT (MiniLM) | 0.866 | 2,312 |
| TF-IDF | 0.407 | 133,730 |
| BERT | 0.336 | 521 |
| Jaccard | 0.241 | 334,158 |

*Accuracy on paraphrase detection task


## API Reference

### Similarity Module

```python
# Core functions
jaccard_similarity(list1, list2) -> float
jaccard_distance(list1, list2) -> float
cosine_similarity(vec1, vec2) -> float
cosine_distance(vec1, vec2) -> float

# Search utilities
find_most_similar_jaccard(query, corpus) -> (index, score)
find_most_similar_cosine(query, corpus) -> (index, score)
top_k_similar(query, corpus, k) -> [(index, score), ...]
pairwise_cosine_similarity(vectors) -> matrix
```

### Embeddings Module

```python
# TF-IDF
TfidfEmbedder(max_features=None, ngram_range=(1,1))
    .fit(documents) -> self
    .embed(text) -> ndarray
    .embed_batch(documents) -> ndarray
    .fit_embed(documents) -> ndarray

# BERT
BertEmbedder(model_name="bert-base-uncased")
    .embed(text) -> ndarray  # Shape: (768,)
    .embed_batch(texts) -> ndarray

# SBERT
SBertEmbedder(model_name="all-MiniLM-L6-v2")
    .embed(text) -> ndarray  # Shape: (384,)
    .embed_batch(texts) -> ndarray
```

### Preprocessing Module

```python
# Functions
tokenize(text) -> List[Token]
remove_punctuation(tokens) -> List[Token]
remove_stopwords(tokens) -> List[Token]
lemmatize_text(text) -> List[str]

# Classes
TextTokenizer(remove_punct=True, remove_stop=False, lowercase=True)
TextLemmatizer(lowercase=True, remove_punct=True)
TextPreprocessor(lowercase=True, remove_punct=True, remove_stop=False, lemmatize=True)
```


## Author

**Preston Hemmy**

GitHub: [@prestonhemmy](https://github.com/prestonhemmy)

LinkedIn: [Preston Hemmy](https://linkedin.com/in/prestonhemmy)