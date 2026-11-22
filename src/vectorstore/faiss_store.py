"""
FAISS Vector Store

Wraps Facebook AI Similarity Search (FAISS) to provide a persistent
vector index with metadata tracking. Supports exact L2 search via
IndexFlatL2 and approximate nearest neighbor search via IndexIVFFlat
with configurable Voronoi cell partitioning.

Index Types:
- flat: Exact L2 search, no training required
- ivf: Approximate search over Voronoi cells, requires training

Persistence:
- Index serialized via faiss.write_index
- Metadata stored as a JSON file

Advantages:
- Sublinear query time with IVF indexing
- Disk persistence for embed-once, query-many workflows
- C++ backend substantially faster than Python-level search

Limitations:
- All vectors must share the same dimensionality
- IVF requires a training step with sufficient data
- Vectors must be float32
"""

import faiss
import numpy as np
import json
import warnings
from pathlib import Path
from typing import Optional


class FaissStore:
    """
    FAISS-backed vector store with metadata persistence.

    Manages a FAISS index alongside a parallel metadata list,
    providing add, search, save, and load operations.

    Example:
        >>> store = FaissStore(dimension=384)
        >>> store.add(embeddings, [{"text": "doc1", "source": "a.txt"}])
        >>> results = store.search(query_vec, k=3)
        >>> results[0]["document"]["text"]
        'doc1'
    """

    def __init__(self, dimension: int, index_type: str = "flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.nlist = 50

        match index_type:
            case "flat":
                self.index = faiss.IndexFlatL2(dimension)
            case "ivf":
                quantizer = faiss.IndexFlatL2(dimension)
                self.index = faiss.IndexIVFFlat(quantizer, dimension, self.nlist)
            case _:
                raise ValueError(f"Unsupported index type: {index_type}")

        self.metadata: list[dict] = []

    def add(self, embeddings: np.ndarray, documents: list[dict]) -> None:
        """
        Adds embeddings to the store.

        Args:
            embeddings: embeddings of shape (n, self.dimension)
            documents: list of dicts {"text": ..., "source": ...}

        Returns: None
        """
        embeddings = embeddings.astype(np.float32)

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Expected dimension {self.dimension}, got {embeddings.shape[1]}")

        if not self.index.is_trained:
            n = len(embeddings)
            if n < self.nlist:
                warnings.warn(f"Only {n} vectors for {self.nlist} centroids. "
                              f"Reducing nlist to {n}. Consider using 'flat' for small datasets.")
                quantizer = faiss.IndexFlatL2(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, n)

            self.index.train(embeddings)

        self.index.add(embeddings)
        self.metadata.extend(documents)

    def search(self, query_embedding: np.ndarray, k: int = 5, nprobe: Optional[int] = None) -> list[dict]:
        """
        Searches the k most similar documents using faiss index for a given query embedding.

        Args:
            query_embedding: embeddings of shape (1, self.dimension)
            k: number of nearest neighbors to retrieve
            nprobe: number nearby cells to search

        Returns:
            list of dicts {"document": {...}, "score": float, "index": int}
        """
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1) # if (self.dimensions,) then (1, self.dimensions,)

        # if nprobe provided and IVF index
        if nprobe is not None and hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe

        distances, indices = self.index.search(query_embedding, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1: continue  # if fewer than k results exist
            results.append({
                "document": self.metadata[idx],
                "score": float(dist),
                "index": int(idx)
            })

        return results

    def save(self, directory: str) -> None:
        """
        Saves this store to disk.
        Args:
            directory: directory to save to

        Returns: None
        """
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "metadata.json", "w") as f:
            json.dump({
                "index_type": self.index_type,
                "metadata": self.metadata,
            }, f)

    @classmethod
    def load(cls, directory: str) -> Optional["FaissStore"]:
        """
        Loads this store from disk.
        Args:
            directory: directory to load from

        Returns:
            FaissStore object
        """
        path = Path(directory)

        index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "metadata.json", "r") as f:
            data = json.load(f)

        # reconstruct from persisted state
        store = cls.__new__(cls)
        store.index = index
        store.dimension = index.d
        store.metadata = data["metadata"]
        store.index_type = data["index_type"]
        store.nlist = 50

        return store
