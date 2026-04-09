"""
FAISS-Backed Vector Store Module

This module provides a vector store layer with FAISS (Facebook AI Similarity
Search) including a vector index that can be persisted to disk.
"""

from .faiss_store import FaissStore

__all__ = ["FaissStore"]