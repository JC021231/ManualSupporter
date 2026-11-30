import os
import logging
import threading
from typing import TypeVar, Optional

logger = logging.getLogger(__name__)

T = TypeVar("T")


class BaseClientManager:
    """
    Base class for lazily initialized client managers.
        - _require_env() validates required environment variables.
        - _get_or_create() uses double-checked locking.

    Subclasses supply a factory to create the client.
    """

    @staticmethod
    def _require_env(key: str) -> str:
        """Read a required environment variable or raise an error."""
        value = os.getenv(key)
        if not value:
            raise EnvironmentError(f"Missing required environment variable: {key}")
        return value

    @classmethod
    def _get_or_create(cls, attr_name: str, lock: threading.Lock, factory):
        """
        Get or create a cached client using double-checked locking.

        Args:
            attr_name: The class attribute name, such as "_minio_client".
            lock: The lock for this client.
            factory: A callable that creates the client without arguments.

        Returns:
            The cached or newly created client.
        """
        # Return an existing client without taking the lock.
        instance = getattr(cls, attr_name, None)
        if instance is not None:
            return instance

        with lock:
            # Recheck under the lock before creating the client.
            instance = getattr(cls, attr_name, None)
            if instance is not None:
                return instance

            instance = factory()
            setattr(cls, attr_name, instance)
            return instance
