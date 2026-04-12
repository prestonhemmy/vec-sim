"""
RAG Search CLI

Command-line interface demonstrating VecSim's full retrieval-augmented
generation pipeline. Embeds a small corpus with SBERT via dask-parallelized
batch processing, indexes into a FAISS vector store, and answers natural
language queries through a LangChain retrieval chain.

Usage:
    python examples/rag_search.py "your question here"
    python examples/rag_search.py --interactive
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import (
    SBertEmbedder,
    batch_embed,
    FaissStore,
    VecSimRetriever,
    build_rag_chain,
    ConversationalRAGAgent,
)
from dotenv import load_dotenv


load_dotenv()

CORPUS = """
    Cosine similarity measures the cosine of the angle between two vectors, capturing orientation \
    rather than magnitude. It is widely used for comparing document embeddings because it is \
    invariant to vector length, which can vary with document size. Values range from 0 to 1 for \
    non-negative vectors such as TF-IDF representations.

    TF-IDF assigns each term a weight equal to its frequency in a document multiplied by the \
    inverse of its frequency across the corpus. This down-weights common terms and highlights \
    distinctive ones. The resulting vectors are high-dimensional and sparse, since a typical \
    document contains only a small fraction of the total vocabulary.

    Sentence-BERT produces fixed-size sentence embeddings by fine-tuning BERT with siamese \
    networks. Unlike raw BERT, SBERT embeddings can be compared directly using cosine similarity \
    without passing both sentences through the model simultaneously, making it practical for \
    large-scale semantic search.

    FAISS is a library for efficient dense vector similarity search. Its flat index performs exact \
    search by scanning all vectors, while its IVF index partitions vectors into Voronoi cells and \
    only searches a subset of cells per query. The nprobe parameter controls how many cells are \
    searched, trading recall for speed.

    Retrieval-augmented generation grounds language model responses in retrieved source documents. \
    A retriever fetches relevant context from a vector store, and the language model generates an \
    answer conditioned on that context. This reduces hallucination compared to unconstrained \
    generation and provides source attribution.
    """.strip()

def main():
    parser = argparse.ArgumentParser(description="VecSim RAG Search CLI")
    parser.add_argument("query", nargs="?", help="Search query")
    parser.add_argument("--interactive", action="store_true", help="Interactive agent mode")
    args = parser.parse_args()

    if not args.query and not args.interactive:
        parser.print_help()
        return

    # Parse corpus into document dicts
    docs = [
        {"text": p.strip(), "source": f"corpus_paragraph_{i}"}
        for i, p in enumerate(CORPUS.split("\n\n"))
        if p.strip()
    ]

    # Embed and index
    sbert = SBertEmbedder()
    texts = [doc["text"] for doc in docs]
    embedding = batch_embed(texts, sbert.embed, batch_size=32, n_workers=4)

    store = FaissStore(dimension=embedding.shape[1])
    store.add(embedding, docs)

    retriever = VecSimRetriever(store=store, embed_fn=sbert.embed)

    if args.interactive:
        agent = ConversationalRAGAgent(retriever=retriever)
        print("\nVecSim RAG Agent (type 'quit' to exit)")

        while True:
            query = input("\nYou: ").strip()
            if query.lower() in ("quit", "exit", "q"): break
            if not query: continue

            response = agent.chat(query)
            print(f"Agent: {response}")

    else:
        chain = build_rag_chain(retriever)
        response = chain.invoke(args.query)

        print(f"\nQuery: {args.query}\n)")
        print(response)

if __name__ == "__main__":
    main()





















