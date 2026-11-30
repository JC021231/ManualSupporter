from typing import Dict, List
from collections import defaultdict


"""
Track the progress and results of workflow tasks by ID.
Each uploaded file receives a unique task ID for status polling.
"""
# Missing keys start with empty node lists.
_tasks_running_list: Dict[str, List[str]] = defaultdict(list)
_tasks_done_list: Dict[str, List[str]] = defaultdict(list)
_tasks_duration: Dict[str, Dict[str, float]] = defaultdict(dict)

# Missing keys start with empty result dictionaries.
_tasks_result: Dict[str, Dict[str, str]] = defaultdict(dict)

_tasks_status: Dict[str, str] = {}

TASK_STATUS_PROCESSING = "processing"  # Task is running.
TASK_STATUS_COMPLETED = "completed"  # Task completed.
TASK_STATUS_FAILED = "failed"  # Task failed.

_NODE_NAME_TO_CN: Dict[str, str] = {
    "upload_file": "Upload file",
    "entry_node": "Check file",
    "pdf_to_md_node": "Convert PDF to Markdown",
    "md_to_img_node": "Process Markdown images",
    "docuemnt_split_node": "Split document",
    "record_item_name_node": "Identify product names",
    "embedding_trunks_node": "Generate embeddings",
    "import_to_milvus_node": "Import into vector database",
    "__end__": "Finish processing",
    # Query workflow nodes.
    "confirm_item_name_node": "Identify products in the question",
    "answer_output_node": "Generate answer",
    "reranker_node": "Rerank results",
    "rrf_merge_node": "Fuse ranked results",
    "web_mcp_search_node": "Search the web",
    "hybrid_vector_search_node": "Search document chunks",
    "hyde_vector_search_node": "Search document chunks with a hypothetical answer"

}


def _to_cn(node_name: str) -> str:
    # Use the display label when one is defined.
    return _NODE_NAME_TO_CN.get(node_name, node_name)


def add_running_task(task_id: str, node_name: str) -> None:
    # Get or initialize the list of running nodes.
    running = _tasks_running_list[task_id]

    # Add the node once.
    if node_name not in running:
        running.append(node_name)


def add_done_task(task_id: str, node_name: str) -> None:
    # Remove the node from the running list.
    if node_name in _tasks_running_list[task_id]:
        _tasks_running_list[task_id].remove(node_name)

    # Get or initialize the list of completed nodes.
    done = _tasks_done_list[task_id]

    # Mark the node complete once.
    if node_name not in done:
        done.append(node_name)


def get_running_task_list(task_id: str) -> List[str]:
    # Map running node IDs to display labels.
    return [_to_cn(n) for n in _tasks_running_list.get(task_id, [])]


def get_done_task_list(task_id: str) -> List[str]:
    # Map completed node IDs to display labels.
    return [_to_cn(n) for n in _tasks_done_list.get(task_id, [])]


def get_task_status(task_id: str) -> str:
    """
    Get the status of the specified task.
    :param task_id:
    :return:
    """
    # Return an empty string for an unknown task.
    return _tasks_status.get(task_id, "")


def update_task_status(task_id: str, status_name: str) -> None:
    # Update the task status.
    _tasks_status[task_id] = status_name


def set_task_result(task_id: str, key: str, value: str) -> None:
    """
    Store task result fields such as answer and error.
    """
    _tasks_result[task_id][key] = value


def get_task_result(task_id: str, key: str, default: str = "") -> str:
    """
    Get task result fields such as answer and error.
    """
    return _tasks_result.get(task_id, {}).get(key, default)
#


def add_node_duration(task_id: str, node_name: str, duration: float) -> None:
    """Record the duration of a step in seconds."""
    cn_name = _to_cn(node_name)
    _tasks_duration[task_id][cn_name] = round(duration, 2)

def get_node_durations(task_id: str) -> Dict[str, float]:
    """Get the durations of all steps."""
    return dict(_tasks_duration.get(task_id, {}))

def get_task_info(task_id: str) -> Dict[str, any]:
    """
    Get the overall status and step progress for a task.
    :param task_id: The task ID.
    :return: Task status, running and completed steps, and step durations.
    """
    return {
        "status": get_task_status(task_id),
        "running_list": get_running_task_list(task_id),
        "done_list": get_done_task_list(task_id),
        "durations": get_node_durations(task_id)
    }
