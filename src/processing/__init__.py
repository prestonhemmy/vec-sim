"""
Batch Processing Utility Module

This module provides dask-accelerated parallel processing for
embedding large document collections across multiple workers.
"""

from .batch_embed import batch_embed

__all__ = ["batch_embed"]