"""Exceptions raised by the query workflow.

These exceptions identify the stage and cause of a failure.
"""


class QueryProcessError(Exception):
    """Base exception for query workflow failures.

    Attributes:
        node_name: The node where the failure occurred.
        cause: The original exception.
    """


    def __init__(
            self,
            message: str,
            node_name: str = "",
            cause: Exception = None
    ):
        """Initialize the exception.

        Args:
            message: The error message.
            node_name: The node name.
            cause: The original exception.
        """
        self.node_name = node_name
        self.cause = cause
        super().__init__(message)

    def __str__(self):
        """Format the error message.

        Returns:
            The error message with the node name and cause, when supplied.
        """
        parts = []
        if self.node_name:
            parts.append(f"[{self.node_name}]")
        parts.append(super().__str__())
        if self.cause:
            parts.append(f"(Cause: {self.cause})")
        return " ".join(parts)


class StateFieldError(QueryProcessError):
    """Invalid workflow state.

    Raised when a required state field is missing, empty, or of the wrong type.

    Attributes:
        field_name: The missing or invalid field.
        expected_type: The expected type, if supplied.
    """

    def __init__(
            self,
            node_name: str = "",
            field_name: str = "",
            expected_type: type = None,
            message: str = "",
            cause: Exception = None,
    ):
        self.field_name = field_name
        self.expected_type = expected_type
        if not message:
            message = f"State field '{field_name}' is missing or invalid"
            if expected_type:
                message += f". Expected type: {expected_type.__name__}"
        super().__init__(message, node_name=node_name, cause=cause)


class ConfigurationError(QueryProcessError):
    """Configuration error.

    Raised when required configuration is missing or invalid.
    """
    pass


class SearchError(QueryProcessError):
    """Search error.

    Raised when vector, hybrid, or web search fails.
    """
    pass


class EmbeddingError(QueryProcessError):
    """Embedding error.

    Raised when a model request or vector generation fails.
    """
    pass


class LLMError(QueryProcessError):
    """Language model error.

    Raised when a model request or response parse fails.
    """
    pass


class StorageError(QueryProcessError):
    """Storage error.

    Raised when a database operation fails.
    """
    pass


class MilvusError(StorageError):
    """Milvus storage error.

    Raised when a Milvus operation fails.
    """
    pass



class MongoDBError(StorageError):
    """MongoDB storage error.

    Raised when a MongoDB operation fails.
    """
    pass


class ValidationError(QueryProcessError):
    """Validation error.

    Raised when the input fails validation.
    """
    pass


class EntityAlignmentError(QueryProcessError):
    """Entity alignment error.

    Raised when knowledge graph entity alignment fails.
    """
    pass


class RerankError(QueryProcessError):
    """Reranking error.

    Raised when document reranking fails.
    """
    pass


class ItemNameConfirmError(QueryProcessError):
    """Product identification error.

    Raised when product identification or confirmation fails.
    """
    pass
