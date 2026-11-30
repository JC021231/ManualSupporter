"""Base classes for query workflow nodes.

Provides a common node interface and shared workflow utilities.
"""
from abc import ABC, abstractmethod
from typing import TypeVar, Optional
import logging

from knowledge.processor.query_processor.config import QueryConfig, get_config
from knowledge.processor.query_processor.exceptions import QueryProcessError
from knowledge.utils.sse_util import push_sse_event,SSEEvent
from knowledge.utils.task_util import add_running_task, add_done_task, get_task_status, get_running_task_list, \
    get_done_task_list

T = TypeVar("T")  # Generic workflow state type.


class BaseNode(ABC):
    """Base class for query workflow nodes.

    Subclasses implement the process method.
    The base class handles logging, task tracking, and errors.

    Attributes:
        name: Node name, overridden by subclasses.
        config: The query configuration.
        logger: The node logger.

    Example:
        >>> class MyNode(BaseNode):
        ...     name = "my_node"
        ...
        ...     def process(self, state):
        ...         # Implement the node's processing logic.
        ...         return state
        ...
        >>> # Use the instance as a LangGraph node.
        >>> node = MyNode()
        >>> workflow.add_node("my_node", node)
    """

    name: str = "base_node"

    def __init__(self, config: Optional[QueryConfig] = None):
        """Initialize the node.

        Args:
            config: Optional node configuration. Defaults to the shared configuration.
        """
        self.config = config or get_config()
        self.logger = logging.getLogger(f"query.{self.name}")

    def __call__(self, state: T) -> T:
        """Execute the node.

        LangGraph calls this method when running the node.
        The wrapper logs progress, tracks the task, and handles errors.

        Args:
            state: The current graph state.

        Returns:
            The updated graph state.

        Raises:
            QueryProcessError: The node failed.
        """
        is_stream = state.get('is_stream')
        task_id = state.get('task_id')

        try:
            self.logger.info(f"--- Starting {self.name} ---")

            if task_id:
                add_running_task(task_id, self.name)  # Mark the node as running.
                # Emit progress for streaming requests.
                if is_stream:
                    self._push_progress(task_id)

            result = self.process(state)
            if task_id:
                add_done_task(task_id, self.name)  # Mark the node as complete.
                # Emit progress for streaming requests.
                if is_stream:
                    self._push_progress(task_id)

            self.logger.info(f"--- Completed {self.name} ---")
            return result
        except Exception as e:
            self.logger.error(f"{self.name} failed: {e}")
            raise QueryProcessError(
                message=str(e),
                node_name=self.name,
                cause=e
            )

    @abstractmethod
    def process(self, state: T) -> T:
        """Apply the node's processing logic.

        Subclasses must implement this method.

        Args:
            state: The graph state.

        Returns:
            The updated graph state.
        """
        pass

    def log_step(self, step_name: str, message: str = ""):
        """Log a processing step.

        Args:
            step_name: The name of the step.
            message: Additional details.
        """
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)

    def _push_progress(self, task_id):
        """
        Emit an event with the task's full progress.
        Args:
            task_id: The task ID.

        Returns:

        """
        push_sse_event(task_id=task_id,
                       event=SSEEvent.PROGRESS,
                       data={
                           "status": get_task_status(task_id),
                           "done_list": get_done_task_list(task_id),
                           "running_list": get_running_task_list(task_id),
                       }
                       )

    def setup_logging(level: int = logging.INFO):
        """Configure logging for the query workflow.

        Args:
            level: The logging level. Defaults to INFO.
        """
        logging.basicConfig(
            level=level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
