"""
Sentence-BERT (SBERT) Embeddings

Sentence-BERT uses siamese and triplet network structures to derive
semantically meaningful sentence embeddings that can be compared using
cosine similarity. Unlike vanilla BERT, SBERT is specifically optimized
for sentence-level similarity tasks.

Default Model: all-MiniLM-L6-v2 (384-dimensional embeddings)

Advantages:
- Optimized for similarity/search tasks
- Faster than vanilla BERT
- Smaller embedding dimension (384 vs 768)
- Better out-of-the-box semantic similarity

Limitations:
- Still requires GPU for best performance
- May not capture very fine-grained distinctions
"""

import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer


class SBertEmbedder:
    """
    Sentence-BERT (SBERT) embedding generator.

    Provides efficient, semantically meaningful sentence embeddings
    optimized for similarity search tasks.

    Example:
        >>> embedder = SBertEmbedder()
        >>> vec = embedder.embed("Hello, world!")
        >>> vec.shape
        (384,)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 device: Optional[str] = None):
        """
        Initializes the SBERT embedder.

        Args:
            model_name: SentenceTransformer model name. Common options include:

                - `all-MiniLM-L6-v2`        (384d, fast, good quality)
                - `all-mpnet-base-v2`       (768d, slower, best quality)
                - `paraphrase-MiniLM-L6-v2` (384d, paraphrase-optimized)

            device: Device to run model on  ('cuda', 'cpu' or None for auto)
        """
        self.model_name = model_name
        self._device = device
        self._model = None


    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self._device)

        return self._model


    def embed(self, text:str) -> np.ndarray:
        """
        Generate SBERT embedding.

        Args:
            text: Input text string.

        Returns:
            1D numpy array (dimension depends on model)
        """
        return self.model.encode(text, convert_to_numpy=True)


    def embed_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = False,
                    normalize: bool = False) -> np.ndarray:
        """
        Generate SBERT embedding for multiple texts.

        Args:
            texts: List of input text strings
            batch_size: Number of texts to process at once
            show_progress: Whether to display progress bar
            normalize: Whether to L2-normalize embeddings

        Returns:
            2D numpy array of shape (n_texts, embedding_dim)
        """
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize
        )


    @property
    def embedding_dim(self) -> int:
        """Get the dimensionality of embeddings."""
        dims = {
            "all-MiniLM-L6-v2": 384,
            "all-mpnet-base-v2": 768,
            "paraphrase-MiniLM-L6-v2": 384,
            "all-distilroberta-v1": 768,
        }
        return dims.get(self.model_name, self.model.get_sentence_embedding_dimension())


def embed_with_sbert(text: str, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Convenience function for one-off SBERT embeddings.

    Note: For multiple embeddings, use SBertEmbedder class to avoid
    repeatedly loading the model.

    Args:
        text: Input text string
        model_name: SentenceTransformer model identifier

    Returns:
        1D numpy array
    """
    embedder = SBertEmbedder(model_name=model_name)
    return embedder.embed(text)
