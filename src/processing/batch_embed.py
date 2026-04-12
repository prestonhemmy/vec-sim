"""
Dask Batch Embedding

Parallelizes embedding computation over document batches using dask.
Partitions a document list into configurable batch sizes and distributes
embedding calls across a thread pool, leveraging GIL release in
C++/PyTorch-backed embedding models.

Threading is preferred over multiprocessing here because embedding
libraries (PyTorch, sklearn) release the GIL during computation,
allowing true thread-level parallelism without the serialization
overhead of separate processes.

Advantages:
- Near-linear speedup for I/O and GIL-releasing workloads
- Minimal memory overhead compared to multiprocessing
- Single-function interface compatible with any embedding method

Limitations:
- Thread-based parallelism assumes GIL-releasing embed functions
- No built-in batched GPU scheduling
"""

import dask.bag as db
import numpy as np


def batch_embed(documents: list[str], embed_fn, batch_size: int = 32, n_workers: int = 4):
    """
    Partition documents into batches, embed in parallel via dask.

    Args:
        documents: Raw text strings
        embed_fn: Callable that takes list[str] and returns np.ndarray
        batch_size: Documents per batch
        n_workers: Parallel workers

    Returns:
        np.ndarray of shape (n_documents, embedding_dim)
    """
    bag = db.from_sequence(documents, partition_size=batch_size)

    # apply 'embed_fn' to each partition of documents
    embedded_partitions = bag.map_partitions(embed_fn)

    # executes the task graph
    results = embedded_partitions.compute(scheduler="threads", num_workers=n_workers)

    return np.vstack(results)
