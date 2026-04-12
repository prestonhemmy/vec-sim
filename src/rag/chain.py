"""
LangChain Retrieval QA Chain

Bridges VecSim's FAISS vector store to LangChain's retrieval chain
interface using LCEL (LangChain Expression Language). Provides a
retriever adapter that implements LangChain's BaseRetriever protocol
and a chain builder that wires retrieval, prompt formatting, and
LLM generation into a single invocable pipeline.

Default LLM: ChatGoogleGenerativeAI (gemini-2.5-falsh) via GOOGLE_API_KEY
Accepts any LangChain-compatible LLM via the BaseLanguageModel interface.

Pipeline:
    query -> retriever -> format docs -> prompt template -> LLM -> string
"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough, RunnableSerializable
from typing import Optional


class VecSimRetriever(BaseRetriever):
    """
    Adapter bridging FaissStore to LangChain's retriever interface.

    Implements BaseRetriever so that FaissStore can be used directly
    in LangChain LCEL chains. Embeds queries via a provided embedding
    function and retrieves the top-k nearest documents.

    Example:
        >>> sbert = SBertEmbedder()
        >>> retriever = VecSimRetriever(store=store, embed_fn=sbert.embed, k=5)
        >>> docs = retriever.invoke("What is cosine similarity?")
        >>> docs[0].page_content
        'Cosine similarity measures the cosine of the angle...'
    """

    store: object   # FaissStore instance
    embed_fn: object    # Callable: str -> np.ndarray
    k: int = 5

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str) -> list[Document]:
        """
        Retrieves relevant documents from a query.

        Internally called by BaseRetriever when a Runnable receives input via
        an invoke() call

        Args:
            query: query to retrieve relevant documents from

        Returns:
            list of documents
        """
        embedded = self.embed_fn(query)
        results = self.store.search(query_embedding=embedded, k=self.k)
        return [
            Document(
                page_content=result["document"]["text"],
                metadata={k: v for k, v in result["document"].items() if k != "text"},
            ) for result in results
        ]


def build_rag_chain(
        retriever: VecSimRetriever,
        llm: Optional[BaseLanguageModel] = None,
        prompt: Optional[PromptTemplate] = None,
) -> RunnableSerializable:
    """
    Construct a retrieval QA chain.

    If no LLM is provided, defaults to ChatGoogleGenerativeAI with
    gemini-2.5-flash via GOOGLE_API_KEY env var.

    Args:
        retriever: retriever instance
        llm: LangeChain-compatible LLM API key
        prompt: prompt to fed to LLM

    Returns:
        Runnable chain that accepts a question string and returns an
        answer string
    """
    if llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    if prompt is None:
        prompt = PromptTemplate.from_template(
            """Answer the question based on the following context. If the context
            does not contain enough information, say so.
    
            Context:
            {context}
    
            Question: {question}
    
            Answer:"""
        )

    def format_documents(docs):
        return "\n\n".join(d.page_content for d in docs)

    return (
        {"context": retriever | format_documents, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

