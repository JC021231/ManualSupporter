"""State types for the query workflow.

Defines the workflow state and helpers for initializing it.
"""

from typing import TypedDict, List
import copy


class QueryGraphState(TypedDict):
    """
    Represents the state of our query graph.
    Attributes:
    Values passed between steps of the query workflow.
    """
    session_id: str # Session ID.
    task_id:str # Task ID.
    message_id: str # Message ID.
    original_query: str # Original question.
    embedding_chunks: list # Hybrid retrieval hits.
    hyde_embedding_chunks: list # Hypothetical document retrieval hits.
    rrf_chunks: list # Fused retrieval hits.
    web_search_docs: list # Web search results.
    reranked_docs: list  # Reranked documents.
    prompt: str  # Model prompt.
    answer: str # Answer.
    item_names: List[str] # Product names.
    rewritten_query: str  # Rewritten question.
    history: list   # Chat history.
    is_stream: bool # Whether to stream the response.


# Default state

DEFAULT_STATE: QueryGraphState = {
    "session_id": "",               # Session ID.
    "task_id": "",               # Task ID.
    "message_id": "",               # Message ID.
    "original_query": "",           # Original question.
    "embedding_chunks": [],         # Hybrid retrieval hits.
    "hyde_embedding_chunks": [],    # Hypothetical document retrieval hits.
    "rrf_chunks": [],               # Fused retrieval hits.
    "web_search_docs": [],          # Web search results.
    "reranked_docs": [],            # Reranked documents.
    "prompt": "",                   # Model prompt.
    "answer": "",                   # Answer.
    "item_names": [],               # Product names.
    "rewritten_query": "",          # Rewritten question.
    "history": [],                  # Chat history.
    "is_stream": False,             # Stream only when requested.
}

def create_default_state(**overrides) -> QueryGraphState:
    """Create a fresh state with optional field overrides.

    Args:
        **overrides: Field values to override.

    Returns:
        A new state with the supplied overrides applied to the defaults.

    """
    state = copy.deepcopy(DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> QueryGraphState:
    """Get a copy of the default state.

    Returns:
        An independent copy of the default state.
    """
    return copy.deepcopy(DEFAULT_STATE)


graph_default_state = DEFAULT_STATE
