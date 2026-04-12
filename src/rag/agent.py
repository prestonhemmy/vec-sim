"""
Conversational RAG Agent

Adds a stateful conversation layer on top of VecSim's retrieval chain
using LangGraph. Tracks message history so follow-up questions maintain
context across exchanges, and supports sliding window truncation to
manage token usage over long conversations.

Graph Structure:
    START → retrieve → generate → END

State is explicit and passed through the graph via AgentState, with
message history accumulating across invocations. Each call to chat()
appends a HumanMessage, runs the graph, and returns the generated
AIMessage content.
"""

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Optional


class AgentState(TypedDict):
    """State schema passed between LangGraph nodes."""
    messages: Annotated[list, "append"] # append to chat history (Human-AIMessage pairs + current HumanMessage)
    context: str                        # retrieved documents

class ConversationalRAGAgent:
    """
    Stateful conversational agent backed by VecSim retrieval.

    Wraps a LangGraph retrieval-generation pipeline with persistent
    conversation state, enabling follow-up questions that reference
    prior exchanges.

    Example:
        >>> agent = ConversationalRAGAgent(retriever=retriever)
        >>> agent.chat("What is cosine similarity?")
        'Cosine similarity measures the cosine of the angle...'
        >>> agent.chat("How does it differ from Euclidean distance?")
        'Unlike cosine similarity, Euclidean distance considers...'
        >>> agent.reset()
    """

    def __init__(self, retriever, llm: Optional[BaseLanguageModel] = None, max_history: Optional[int] = None):
        if llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

        self.retriever = retriever
        self.llm = llm
        self.max_history = max_history
        self.state: AgentState = {"messages": [], "context": ""}

        # build graph
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)

        self.graph = graph.compile()

    def _retrieve(self, state: AgentState) -> dict:
        """Retrieve node action. Returns retrieved documents."""
        latest = state["messages"][-1]
        result = self.retriever.invoke(latest.content)
        return {"context": "\n\n".join(r.page_content for r in result)}

    def _generate(self, state: AgentState) -> dict:
        """Generate node actions. Invokes the LLM and returns AIMessage response."""
        # sliding window message history truncation (2 * max_history pairs + 1 unanswered)
        if self.max_history is not None:
            state["messages"] = state["messages"][-(self.max_history * 2 + 1):]

        system_prompt = (
            "Answer based on the following context. If the context "
            "does not contain enough information, say so.\n\n"
            f"Context:\n{state['context']}"
        )

        prompt = [{"role": "system", "content": system_prompt}] + state["messages"]
        response = self.llm.invoke(prompt)
        return {"messages": [response]}

    def chat(self, message: str) -> str:
        """
        Send a message and get a response. Maintains conversation history.

        Args:
            message: question to send to the agent

        Returns:
            agent response
        """
        self.state["messages"].append(HumanMessage(content=message))
        self.state = self.graph.invoke(self.state)
        latest = self.state["messages"][-1]
        return latest.content

    def reset(self) -> None:
        """Clear conversation history."""
        self.state = {"messages": [], "context": ""}
