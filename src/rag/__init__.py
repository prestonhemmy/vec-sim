"""
Retrieval-Augmented Generation Module

This module provides a LangChain-integrated RAG pipeline, bridging
VecSim's vector store and embedding layers to LLM-backed question
answering with source-grounded retrieval.
"""

from .chain import VecSimRetriever, build_rag_chain
from .agent import ConversationalRAGAgent

__all__ = [
    "VecSimRetriever",
    "build_rag_chain",
    "ConversationalRAGAgent",
]