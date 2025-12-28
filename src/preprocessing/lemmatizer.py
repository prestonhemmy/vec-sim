"""
Text Lemmatization

Lemmatization reduces words to their base or dictionary form (lemma).
Unlike stemming, lemmatization considers the context and part of speech
to produce valid words.

Examples:
    - "running" → "run"
    - "better" → "good"
    - "geese" → "goose"
"""

from typing import List
from spacy.tokens import Token

from .tokenizer import tokenize


def lemmatize_tokens(tokens: List[Token]) -> List[str]:
    """
    Convert spaCy tokens to their lemmatized form.

    Args:
        tokens: List of spaCy Token objects

    Returns:
        List of lemma strings
    """
    return [token.lemma_ for token in tokens]


def lemmatize_text(text: str) -> List[str]:
    """
    Tokenize and lemmatize text in one step.

    Args:
        text: Input text string

    Returns:
        List of lemma strings
    """
    tokens = tokenize(text)
    return lemmatize_tokens(tokens)


def lemmatize_to_string(text: str, sep: str = " ") -> str:
    """
    Lemmatize text and join back into a string.

    Args:
        text: Input text string
        sep: String to join lemmas with

    Returns:
        Lemmatized text as a single string
    """
    lemmas = lemmatize_text(text)
    return sep.join(lemmas)


class TextLemmatizer:
    """
    Configurable text lemmatizer.

    Example:
        >>> lemmatizer = TextLemmatizer(lowercase=True)
        >>> lemmatizer.lemmatize("The Dogs are RUNNING")
        ['the', 'dog', 'be', 'run']
    """

    def __init__(self, lowercase: bool = True, remove_punct: bool = True,
                 remove_stop: bool = False):
        """
        Initialize lemmatizer with options.

        Args:
            lowercase: Convert lemmas to lowercase
            remove_punct: Skip punctuation tokens
            remove_stop: Skip stopword tokens
        """
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.remove_stop = remove_stop


    def lemmatize(self, text: str) -> List[str]:
        """
        Lemmatize text with configured preprocessing.

        Args:
            text: Input text string

        Returns:
            List of lemma strings
        """
        tokens = tokenize(text)

        lemmas = []
        for token in tokens:
            if self.remove_punct and token.is_punct:
                continue
            if self.remove_stop and token.is_stop:
                continue
            if token.is_space:
                continue

            lemma = token.lemma_
            if self.lowercase:
                lemma = lemma.lower()

            lemmas.append(lemma)

        return lemmas


    def lemmatize_to_string(self, text: str, sep: str = " ") -> str:
        """
        Lemmatize text and return as a single string.

        Args:
            text: Input text string
            sep: String to join lemmas

        Returns:
            Lemmatized text string
        """
        lemmas = self.lemmatize(text)
        return sep.join(lemmas)


    def __call__(self, text: str) -> List[str]:
        """Allow lemmatizer to be called directly."""
        return self.lemmatize(text)


class TextPreprocessor:
    """
    Combined preprocessing pipeline for text preparation.

    Combines tokenization, lemmatization, and filtering into
    a single reusable preprocessor.

    Example:
        >>> preprocessor = TextPreprocessor(
        ...     lowercase=True,
        ...     remove_punct=True,
        ...     remove_stop=True,
        ...     lemmatize=True
        ... )
        >>> preprocessor.process("The cats are running!")
        ['cat', 'run']
    """

    def __init__(self, lowercase: bool = True, remove_punct: bool = True,
                 remove_stop: bool = False, lemmatize: bool = True, min_len = 1):
        """
        Initialize preprocessor.

        Args:
            lowercase: Convert to lowercase
            remove_punct: Remove punctuation
            remove_stop: Remove stopwords
            lemmatize: Apply lemmatization
            min_len: Minimum token/lemma length
        """
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.remove_stop = remove_stop
        self.lemmatize = lemmatize
        self.min_len = min_len


    def process(self, text: str) -> List[str]:
        """
        Process text through the full pipeline.

        Args:
            text: Input text string

        Returns:
            List of processed tokens/lemmas
        """
        tokens = tokenize(text)

        res = []
        for token in tokens:
            if self.remove_punct and token.is_punct:
                continue
            if self.remove_stop and token.is_stop:
                continue
            if token.is_space:
                continue

            if self.lemmatize:
                word = token.lemma_
            else:
                word = token.text

            if self.lowercase:
                word = word.lower()

            if len(word) < self.min_len:
                continue

            res.append(word)

        return res


    def process_to_string(self, text: str, sep: str = " ") -> str:
        """
        Process text and return as a single string.

        Useful for TF-IDF and other models expecting string input.

        Args:
            text: Input text string
            sep: String to join tokens

        Returns:
            Processed text string
        """
        words = self.process(text)
        return sep.join(words)


    def __call__(self, text: str) -> List[str]:
        """Allow preprocessor to be called directly."""
        return self.process(text)
