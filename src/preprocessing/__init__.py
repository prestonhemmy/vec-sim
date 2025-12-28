"""
Text Preprocessing Module

This module provides utilities for preparing text data for similarity
computations, including tokenization, lemmatization, and various filtering
operations.
"""

from .tokenizer import (
    tokenize,
    tokenize_to_strings,
    remove_punctuation,
    remove_stopwords,
    remove_whitespace,
    filter_by_pos,
    filter_by_length,
    TextTokenizer,
)

from .lemmatizer import (
    lemmatize_tokens,
    lemmatize_text,
    lemmatize_to_string,
    TextLemmatizer,
    TextPreprocessor,
)

__all__ = [
    # Tokenization
    "tokenize",
    "tokenize_to_strings",
    "remove_punctuation",
    "remove_stopwords",
    "remove_whitespace",
    "filter_by_pos",
    "filter_by_length",
    "TextTokenizer",

    # Lemmatization
    "lemmatize_tokens",
    "lemmatize_text",
    "lemmatize_to_string",
    "TextLemmatizer",

    # Combined
    "TextPreprocessor",
]