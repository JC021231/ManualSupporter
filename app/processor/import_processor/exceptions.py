"""
Exceptions raised by the import workflow.

These exceptions identify the stage and cause of a failure.
"""


class ImportProcessError(Exception):
    """Base exception for import workflow failures."""

    def __init__(self, message: str, node_name: str = "", cause: Exception = None):
        self.node_name = node_name
        self.cause = cause
        super().__init__(message)

    def __str__(self):
        parts = []
        if self.node_name:
            parts.append(f"[{self.node_name}]")
        parts.append(super().__str__())
        if self.cause:
            parts.append(f"(Cause: {self.cause})")
        return " ".join(parts)



class StateFieldError(ImportProcessError):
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


class ConfigurationError(ImportProcessError):
    """Required configuration is missing or invalid."""
    pass


class FileProcessingError(ImportProcessError):
    """A file is missing, unsupported, or could not be read or written."""
    pass


class PdfConversionError(FileProcessingError):
    """MinerU could not convert the PDF."""
    pass


class ImageProcessingError(FileProcessingError):
    """An image summary or upload failed."""
    pass


class DocumentSplitError(ImportProcessError):
    """Document splitting failed."""
    pass


class EmbeddingError(ImportProcessError):
    """A model call or embedding generation failed."""
    pass


class LLMError(ImportProcessError):
    """A language model request or response parse failed."""
    pass


class StorageError(ImportProcessError):
    """A storage operation failed."""
    pass


class MilvusError(StorageError):
    """A Milvus operation failed."""
    pass


class MinioError(StorageError):
    """A MinIO operation failed."""
    pass


class ValidationError(ImportProcessError):
    """The input failed validation."""
    pass
