"""
BERT Embeddings

Bidirectional Encoder Representations from Transformers (BERT) provides
contextualized word embeddings by processing text bidirectionally. This
module extracts document-level embeddings by mean-pooling token representations.

Model: bert-base-uncased (768-dimensional embeddings)

Advantages:
- Rich semantic understanding
- Handles polysemy and context
- State-of-the-art performance on many NLP tasks

Limitations:
- Computationally expensive
- Maximum sequence length (512 tokens)
- Requires more memory
"""

import numpy as np
from typing import List, Optional
import torch
from transformers import BertTokenizer, BertModel


class BertEmbedder:
    """
    BERT-based text embedding generator.

    Uses mean pooling over the last hidden state to generate fixed-size
    document embeddings from variable-length text inputs.

    Example:
        >>> embedder = BertEmbedder()
        >>> vec = embedder.embed("Hello, world!")
        >>> vec.shape
        (768,)
    """

    def __init__(self, model_name: str = "bert-base-uncased",
                 device: Optional[str] = None, max_len: int = 512):
        """
        Initialize the BERT embedder.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on ('cuda', 'cpu' or None for auto)
            max_len: Maximum sequence length for tokenization
        """
        self.model_name = model_name
        self.max_len = max_len

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else: self.device = device

        # Lazing loading: Models loaded on first use
        self._tokenizer = None
        self._model = None


    @property
    def tokenizer(self) -> BertTokenizer:
        """Lazy-load the tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = BertTokenizer.from_pretrained(self.model_name)

        return self._tokenizer


    @property
    def model(self) -> BertModel:
        """Lazy-load the model."""
        if self._model is None:
            self._model = BertModel.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()

        return self._model


    def embed(self, text: str) -> np.ndarray:
        """
        Generate BERT embedding for a single text.

        Uses mean pooling over all token embeddings (excluding special tokens)
        to create fixed-size document embeddings.

        Args:
            text: Input text string

        Returns:
            1D numpy array of size (768,)
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_len,
            truncation=True,
            padding=True
        )

        inputs = {key: val.to(self.device) for key, val in inputs.items()}

        with torch.no_grad():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

            # Mean pooling over sequence dimension
            attention_mask = inputs["attention_mask"].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state

            # Mask padding tokens and compute mean
            masked_embeddings = token_embeddings * attention_mask
            sum_embeddings = masked_embeddings.sum(dim=1)
            counts = attention_mask.sum(dim=1)

            mean_pooled = sum_embeddings / counts

        return mean_pooled.squeeze().cpu().numpy()


    def embed_batch(self, texts: List[str], batch_size: int = 32,
                    show_progress: bool = False) -> np.ndarray:
        """
        Generate BERT embedding for a list of texts.

        Args:
            texts: List of input text strings
            batch_size: Number of texts to process in each batch
            show_progress: Whether to display progress bar

        Returns:
            2D numpy array of size (n_texts, 768)
        """
        embeddings = []

        it = range(0, len(texts), batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                it = tqdm(it, desc="Embedding")
            except ImportError:
                pass

        for i in it:
            batch = texts[i : i + batch_size]

            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                max_length=self.max_len,
                truncation=True,
                padding=True
            )

            inputs = {key: val.to(self.device) for key, val in inputs.items()}

            with torch.no_grad():
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )

                # Mean pooling over sequence dimension
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                token_embeddings = outputs.last_hidden_state

                # Mask padding tokens and compute mean
                masked_embeddings = token_embeddings * attention_mask
                sum_embeddings = masked_embeddings.sum(dim=1)
                counts = attention_mask.sum(dim=1)

                mean_pooled = sum_embeddings / counts

            embeddings.append(mean_pooled.cpu().numpy())

        return np.vstack(embeddings)


    @property
    def embedding_dim(self) -> int:
        """Get the dimensionality of embeddings."""
        return 768  # BERT base hidden size


def embed_with_bert(text: str, model_name: str = "bert-base-uncased") -> np.ndarray:
    """
    Convenience function for one-off BERT embeddings.

    Note: For multiple embeddings, use BertEmbedder class to avoid
    repeatedly loading the model

    Args:
        text: Input text string
        model_name: HuggingFace model identifier

    Returns:
        1D numpy array of size (768,)
    """
    embedder = BertEmbedder(model_name=model_name)
    return embedder.embed(text)
