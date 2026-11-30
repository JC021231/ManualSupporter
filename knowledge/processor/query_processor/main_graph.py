"""Query workflow graph.

Build the knowledge base query workflow with LangGraph.
"""

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from dotenv import load_dotenv
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.processor.query_processor.nodes.confirm_item_name_node import ConfirmItemNameNode
from knowledge.processor.query_processor.nodes.hybrid_vector_search_node import HybridVectorSearchNode
from knowledge.processor.query_processor.nodes.hyde_vector_search_node import HyDEVectorSearchNode
from knowledge.processor.query_processor.nodes.web_mcp_search_node import WebMCPSearchNode
from knowledge.processor.query_processor.nodes.rrf_merge_node import RRFMergeNode
from knowledge.processor.query_processor.nodes.reranker_node import RerankerNode
from knowledge.processor.query_processor.nodes.answer_output_node import AnswerOutputNode

# Load environment settings.
load_dotenv()


def route_after_item_confirm(state: QueryGraphState) -> bool:
    """Route the query after product identification.

    Skip retrieval when the state already contains an answer.

    Args:
        state: The query graph state.

    Returns:
        True if retrieval can be skipped, otherwise False.
    """
    if state.get("answer"):
        return True
    return False


def create_query_graph() -> CompiledStateGraph:
    """Build the query workflow graph.

    Returns:
        The compiled StateGraph.

    Workflow structure::

        item_name_confirm
              │
              ├── (Answer already available) ──────────────────────────> answer_output
              │                                            │
              └── (Retrieval needed)                                  │
                   │                                       │
                   v                                       │
              multi_search                                 │
                   │                                       │
             ┌─────┼──────────┐                            │
             │     │          │                            │
             v     v          v                            │
        embedding  hyde    web_mcp                         │
             │     │          │                            │
             └─────┼──────────┘                            │
                   │                                       │
                   v                                       │
                 join                                      │
                   │                                       │
                   v                                       │
                  rrf                                      │
                   │                                       │
                   v                                       │
                rerank                                     │
                   │                                       │
                   v                                       │
             answer_output <───────────────────────────────┘
                   │
                   v
                  END
    """

    # Create the LangGraph workflow.
    workflow = StateGraph(QueryGraphState)  # type:ignore

    # Instantiate the workflow nodes.
    nodes = {
        "item_name_confirmed_node": ConfirmItemNameNode(),
        "multi_search": lambda x: x,  # Branch point for parallel retrieval.
        "hybrid_vector_search_node": HybridVectorSearchNode(),
        "hyde_vector_search_node": HyDEVectorSearchNode(),
        "web_mcp_search_node": WebMCPSearchNode(),
        "join": lambda x: {},  # Join point for parallel retrieval.
        "rrf_merge_node": RRFMergeNode(),
        "reranker_node": RerankerNode(),
        "answer_output_node": AnswerOutputNode(),
    }

    # Register the nodes.
    for name, node in nodes.items():
        workflow.add_node(name, node)  # type:ignore

    # Set the entry point.
    workflow.set_entry_point("item_name_confirmed_node")

    # Choose whether to retrieve documents after product identification.
    workflow.add_conditional_edges(
        "item_name_confirmed_node",
        route_after_item_confirm,
        {
            False: "multi_search",
            True: "answer_output_node",
        },
    )

    # Run the retrieval branches in parallel.
    workflow.add_edge("multi_search", "hybrid_vector_search_node")
    workflow.add_edge("multi_search", "hyde_vector_search_node")
    workflow.add_edge("multi_search", "web_mcp_search_node")

    # Join the retrieval branches.
    workflow.add_edge("hybrid_vector_search_node", "join")
    workflow.add_edge("hyde_vector_search_node", "join")
    workflow.add_edge("web_mcp_search_node", "join")

    # Connect the remaining stages.
    workflow.add_edge("join", "rrf_merge_node")
    workflow.add_edge("rrf_merge_node", "reranker_node")
    workflow.add_edge("reranker_node", "answer_output_node")
    workflow.add_edge("answer_output_node", END)

    # Return the compiled graph.
    return workflow.compile()


# Create the shared query graph.
query_app = create_query_graph()

if __name__ == "__main__":
    print("=" * 60)
    print("Testing the query workflow")
    print("=" * 60)

    # Scenario 1: A query with a specific product goes through retrieval.
    print("\nScenario 1: Run the full workflow for a specific product")
    print("-" * 60)

    mock_state_1 = {
        "original_query": "RS-12 数字万用表如何测量直流电压？",
        "session_id": "test_session_main_graph",
        "task_id": "test_task_001",
        "is_stream": False,
    }

    result_1 = query_app.invoke(mock_state_1)


    print(f"\n  Results:")
    print(f"  Product: {result_1.get('item_names')}")
    print(f"  Rewritten query: {result_1.get('rewritten_query')}")
    answer_1 = result_1.get("answer", "")
    print(f"  Answer: {answer_1[:200]}..." if len(answer_1) > 200 else f"  Answer: {answer_1}")

    # Scenario 2: An ambiguous product leads to a clarification.
    print("\n\nScenario 2: Return options for an ambiguous product")
    # print("-" * 60)
    #
    # mock_state_2 = {
    #     "original_query": "万用表怎么测电压？",
    #     "session_id": "test_session_main_graph",
    #     "task_id": "test_task_002",
    #     "is_stream": False,
    # }
    #
    # print(f"  Query: {mock_state_2['original_query']}")
    #
    # result_2 = query_app.invoke(mock_state_2)
    #
    # print(f"\n  Results:")
    # print(f"  Product: {result_2.get('item_names')}")
    # answer_2 = result_2.get("answer", "")
    # print(f"  Answer: {answer_2}")
    #
    # print("\n" + "=" * 60)
    # print("All test scenarios finished")
