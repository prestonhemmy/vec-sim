"""
Text Tokenization

Tokenization is the process of breaking text into individual units (tokens).
This module provides tokenization utilities using spaCy, along with common
filtering operations for text preprocessing pipelines.
"""

from typing import List
import spacy
from spacy.tokens import Token

_nlp = None # lazy loading pattern


def get_nlp():
    """Get or initialize the spaCy NLP model."""
    global _nlp

    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")

    return _nlp


def tokenize(text: str) -> List[Token]:
    """
    Tokenize text using spaCy.

    Args:
        text: Input text string

    Returns:
        List of spaCy Token objects
    """
    nlp = get_nlp()
    doc = nlp(text)
    return list(doc)


def tokenize_to_strings(text: str) -> List[str]:
    """
    Tokenize text and return as strings.

    Args:
        text: Input text string

    Returns:
        List of token strings
    """
    return [token.text for token in tokenize(text)]


def remove_punctuation(tokens: List[Token]) -> List[Token]:
    """
    Filter out punctuation tokens.

    Args:
        tokens: List of spaCy Token objects

    Returns:
        Filtered list with punctuation removed
    """
    return [token for token in tokens if not token.is_punct]


def remove_stopwords(tokens: List[Token]) -> List[Token]:
    """
    Filter out stopwords.

    Stopwords are common words (the, is, at, etc.) that typically
    do not carry significant meaning for NLP tasks

    Args:
        tokens: List of spaCy Token objects

    Returns:
        Filtered list with stopwords removed
    """
    return [token for token in tokens if not token.is_stop]


def remove_whitespace(tokens: List[Token]) -> List[Token]:
    """
    Filter out whitespace tokens.

    Args:
        tokens: List of spaCy Token objects

    Returns:
        Filtered list with whitespace removed
    """
    return [token for token in tokens if not token.is_space]


def filter_by_pos(tokens: List[Token], pos_filter: List[str]) -> List[Token]:
    """
    Filter tokens by POS tag.

    Args:
        tokens: List of spaCy Token objects
        pos_filter: List of POS tags to filter by ('NOUN', 'VERB', etc.)

    Returns:
        Filtered token list
    """
    return [token for token in tokens if token.pos_ in pos_filter]


def filter_by_length(tokens: List[Token], min_length: int = 1,
                     max_length: int = None) -> List[Token]:
    """
    Filter tokens by character length.

    Args:
        tokens: List of spaCy Token objects
        min_length: Minimum token length (inclusive)
        max_length: Maximum token length (inclusive) or None for no limit

    Returns:
        Filtered token list
    """
    filtered = [token for token in tokens if len(token.text) >= min_length]
    if max_length is not None:
        filtered = [token for token in tokens if len(token.text) <= max_length]

    return filtered


class TextTokenizer:
    """
    Configurable text tokenizer with preprocessing pipeline.

    Example:
        >>> tokenizer = TextTokenizer(
        ...     remove_punct=True,
        ...     remove_stop=True,
        ...     lowercase=True
        ... )
        >>> tokenizer.tokenize("Hello, World! This is a test.")
        ['hello', 'world', 'test']
    """

    def __init__(self, remove_punct: bool = True, remove_stop: bool = False,
                 remove_space: bool = True, lowercase: bool = True, min_len: int = 1,
                 max_len: int = None, pos_filter: List[str] = None):
        """
        Initialize tokenizer with preprocessing options.

        Args:
            remove_punct: Remove punctuation tokens
            remove_stop: Remove stopword tokens
            remove_space: Remove whitespace tokens
            lowercase: Convert tokens to lowercase
            min_len: Minimum token length
            max_len: Maximum token length
            pos_filter: List of POS tags ('NOUN', 'VERB', etc.) to filter by (None for no filtering)
        """
        self.remove_punct = remove_punct
        self.remove_stop = remove_stop
        self.remove_space = remove_space
        self.lowercase = lowercase
        self.min_len = min_len
        self.max_len = max_len
        self.pos_filter = pos_filter


    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize and preprocess text.

        Args:
            text: Input text string

        Returns:
            List of processed token strings
        """
        tokens = tokenize(text)

        if self.remove_punct:
            tokens = remove_punctuation(tokens)

        if self.remove_stop:
            tokens = remove_stopwords(tokens)

        if self.remove_space:
            tokens = remove_whitespace(tokens)

        if self.pos_filter:
            tokens = filter_by_pos(tokens, self.pos_filter)

        tokens = filter_by_length(tokens, self.min_len, self.max_len)

        if self.lowercase:
            return [token.text.lower() for token in tokens]

        return [token.text for token in tokens]


    def __call__(self, text: str) -> List[str]:
        """Allow tokenizer to be called directly"""
        return self.tokenize(text)
