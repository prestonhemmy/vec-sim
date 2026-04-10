"""
Processing Utility Module

This module handles document partitioning and parallelism for batch embeddings
using Dask.
"""

from .batch_embed import batch_embed

__all__ = ["batch_embed"]