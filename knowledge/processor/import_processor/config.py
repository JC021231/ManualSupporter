"""
Configuration for the document import workflow.

Environment variables can override service and model settings.
"""

from dataclasses import dataclass, field
from typing import Set, Optional
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ImportConfig:
    """Document import settings."""

    # Document processing
    max_content_length: int = 1000  # Maximum chunk length.
    img_content_length: int = 200  # Maximum image context length.
    min_content_length: int = 200  # Minimum target length when merging short chunks.
    overlap_sentences: int = 1  # Number of overlapping sentences between chunks.
    item_name_trunk_k: int = 3  # Number of chunks used to identify the product.
    item_name_trunk_size: int = 2500  # Maximum text length for each product-identification chunk.

    image_extensions: Set[str] = field(
        default_factory=lambda: {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
    )

    # Language and vision models
    openai_api_base: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_BASE", "")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    vl_model: str = field(
        default_factory=lambda: os.getenv("VL_MODEL", "")
    )
    item_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "")
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("MODEL", "")
    )

    # Milvus settings
    milvus_url: str = field(
        default_factory=lambda: os.getenv("MILVUS_URL", "")
    )
    chunks_collection: str = field(
        default_factory=lambda: os.getenv("CHUNKS_COLLECTION", "")
    )
    item_name_collection: str = field(
        default_factory=lambda: os.getenv("ITEM_NAME_COLLECTION", "")
    )
    entity_name_collection: str = field(
        default_factory=lambda: os.getenv("ENTITY_NAME_COLLECTION", "")
    )


    # MinIO settings
    minio_endpoint: str = field(
        default_factory=lambda: os.getenv("MINIO_ENDPOINT", "")
    )
    minio_access_key: str = field(
        default_factory=lambda: os.getenv("MINIO_ACCESS_KEY", "")
    )
    minio_secret_key: str = field(
        default_factory=lambda: os.getenv("MINIO_SECRET_KEY", "")
    )
    minio_bucket: str = field(
        default_factory=lambda: os.getenv("MINIO_BUCKET_NAME", "")
    )
    minio_secure: bool = False

    # Embedding settings
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1024"))
    )
    embedding_batch_size: int = 1

    # Request rate limits
    requests_per_minute: int = 15  # Rate limit for image summaries.

    @classmethod
    def from_env(cls) -> "ImportConfig":
        """Load configuration from the environment."""
        return cls()

    # Build the public base URL from the configured MinIO endpoint.
    def get_minio_base_url(self):
        base_protocol = "https://" if self.minio_secure else "http://"
        return base_protocol + f"{self.minio_endpoint}"


# Shared configuration
_config: Optional[ImportConfig] = None


def get_config() -> ImportConfig:
    """Get the shared import configuration."""
    global _config
    if _config is None:
        _config = ImportConfig.from_env()
    return _config
