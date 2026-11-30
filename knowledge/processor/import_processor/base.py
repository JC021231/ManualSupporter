"""
Base classes for document import nodes.

Provides a common node interface and shared workflow utilities.
"""

from abc import ABC, abstractmethod
import time
from typing import TypeVar, Optional
import logging

from knowledge.processor.import_processor.config import ImportConfig, get_config
from knowledge.processor.import_processor.exceptions import ImportProcessError
from knowledge.utils.task_util import add_running_task, add_done_task, add_node_duration

T = TypeVar("T")  # Generic workflow state type.


class BaseNode(ABC):
    """
    Base class for document import nodes.

    Subclasses implement the process method.
    The base class handles logging, task tracking, and errors.

    Example:
        class MyNode(BaseNode):
            name = "my_node"

            def process(self, state):
                # Implement the node's processing logic.
                return state

        # Use the instance as a LangGraph node.
        node = MyNode()
        workflow.add_node("my_node", node)
    """

    name: str = "base_node"  # Node name, overridden by subclasses.

    def __init__(self, config: Optional[ImportConfig] = None):
        """
        Initialize the node.

        Args:
            config: Optional node configuration. Defaults to the shared configuration.
        """
        self.config = config or get_config()
        self.logger = logging.getLogger(f"import.{self.name}")

    def __call__(self, state: T) -> T:
        """
        Execute the node.

        LangGraph calls this method when running the node.
        The wrapper logs progress, tracks the task, and handles errors.

        Args:
            state: The workflow state.

        Returns:
            The updated workflow state.

        Raises:
            ImportProcessError: The node failed.
        """
        task_id = state.get('task_id', '')
        try:
            # Mark the node as running.
            self.logger.info(f"--- Starting {self.name} ---")

            # Run the node.
            if task_id:
                add_running_task(task_id, self.name)
            start_time = time.time()
            result = self.process(state)
            duration = time.time() - start_time
            if task_id:
                add_done_task(task_id, self.name)
                add_node_duration(task_id, self.name, duration)


            # Record successful completion.
            self.logger.info(f"--- Completed {self.name} ---")

            return result
        except Exception as e:
            self.logger.error(f"{self.name} failed: {e}")
            raise ImportProcessError(
                message=str(e),
                node_name=self.name,
                cause=e
            )

    @abstractmethod
    def process(self, state: T) -> T:
        """
        Apply the node's processing logic.

        Subclasses must implement this method.

        Args:
            state: The workflow state.

        Returns:
            The updated workflow state.
        """
        pass

    def log_step(self, step_name: str, message: str = ""):
        """
        Log a processing step.

        Args:
            step_name: The name of the step.
            message: Additional details.
        """
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)


# Logging configuration
def setup_logging(level: int = logging.INFO):
    """
    Configure logging for the import workflow.

    Args:
        level: The logging level.
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
