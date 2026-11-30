import logging
import uuid
from typing import List, Dict, Any

from knowledge.processor.query_processor.main_graph import query_app
from knowledge.utils.mongo_history_util import get_recent_messages, clear_history
from knowledge.utils.task_util import update_task_status, TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, \
    TASK_STATUS_FAILED, get_task_result

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryService:
    @staticmethod
    def generate_session_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def generate_task_id():
        return str(uuid.uuid4().hex[:12])

    def run_query_graph(self, session_id: str, task_id: str, query: str, is_stream: bool):
        """
        Run the query pipeline.
        Args:
            session_id: The conversation ID.
            task_id: The query task ID.
            query: The question to answer.
            is_stream: Whether to stream the response.
        Returns:
        """
        # Mark the task as processing.
        update_task_status(task_id=task_id, status_name=TASK_STATUS_PROCESSING)

        # Build the initial query state.
        query_init_state = {
            "session_id": session_id,
            "task_id": task_id,
            "original_query": query,
            "is_stream": is_stream
        }

        # Run the query and update the task status.
        try:
            # Invoke the compiled graph.
            query_app.invoke(query_init_state)
            # Mark the task as completed.
            update_task_status(task_id=task_id, status_name=TASK_STATUS_COMPLETED)

        # Mark the task as failed if the graph raises an exception.
        except Exception as e:
            logger.error(f"Query workflow failed: {str(e)}")
            update_task_status(task_id=task_id, status_name=TASK_STATUS_FAILED)

    def get_task_result(self, task_id: str):
        answer = get_task_result(task_id=task_id, key="answer")
        return answer

    def get_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        # Load the requested number of recent messages from this session.
        records = get_recent_messages(session_id, limit=limit)
        return [
            {
                "_id": str(r.get("_id", "")),
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "item_names": r.get("item_names", []),
                "ts": r.get("ts"),
            }
            for r in records
        ]

    def clear_history(self, session_id: str) -> int:
        return clear_history(session_id)
