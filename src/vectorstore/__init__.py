"""
Vector Store Module

This module provides vector indexing and retrieval backed by FAISS,
supporting both exact (flat) and approximate (IVF) nearest neighbor
search with metadata persistence.
"""

from .faiss_store import FaissStore

__all__ = ["FaissStore"]