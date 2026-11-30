import threading
from typing import Optional
from typing import TypeVar, Optional
import logging

from pymilvus.milvus_client import milvus_client

logger = logging.getLogger(__name__)


from minio import Minio
from pymilvus import MilvusClient
from dotenv import load_dotenv
from knowledge.utils.clients.base import BaseClientManager
from pymongo.database import Database
from pymongo import MongoClient

load_dotenv()


class StorageClients(BaseClientManager):
    """Clients for MinIO, Milvus, and MongoDB."""

    _minio_client: Optional[Minio] = None
    _minio_lock = threading.Lock()

    _milvus_client: Optional[MilvusClient] = None
    _milvus_lock = threading.Lock()

    _mongo_db: Optional[Database] = None
    _mongo_lock = threading.Lock()

    # ── MinIO ──
    @classmethod
    def get_minio_client(cls) -> Minio:
        return cls._get_or_create("_minio_client", cls._minio_lock, cls._create_minio_client)

    @classmethod
    def _create_minio_client(cls) -> Minio:
        try:
            endpoint = cls._require_env("MINIO_ENDPOINT")
            access_key = cls._require_env("MINIO_ACCESS_KEY")
            secret_key = cls._require_env("MINIO_SECRET_KEY")
            bucket_name = cls._require_env("MINIO_BUCKET_NAME")

            client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=False)

            if not client.bucket_exists(bucket_name):
                client.make_bucket(bucket_name)
                logger.info(f"MinIO bucket '{bucket_name}' was created")
            else:
                logger.info(f"MinIO bucket '{bucket_name}' already exists")

            logger.info(f"MinIO client initialized (endpoint={endpoint})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"MinIO client creation failed: {e}")
            raise ConnectionError(f"MinIO connection failed: {e}") from e

    # ── Milvus ──
    @classmethod
    def get_milvus_client(cls) -> MilvusClient:
        return cls._get_or_create("_milvus_client", cls._milvus_lock, cls._create_milvus_client)

    @classmethod
    def _create_milvus_client(cls) -> MilvusClient:
        try:
            milvus_uri = cls._require_env("MILVUS_URI")

            client = MilvusClient(uri=milvus_uri)
            logger.info(f"Milvus client initialized (endpoint={milvus_uri})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Milvus client creation failed: {e}")
            raise ConnectionError(f"Milvus connection failed: {e}") from e


    # ── MongoDB ──
    @classmethod
    def get_mongo_db(cls) -> Database:
        return cls._get_or_create("_mongo_db", cls._mongo_lock, cls._create_mongo_db)

    @classmethod
    def _create_mongo_db(cls) -> Database:
        try:
            mongo_url = cls._require_env("MONGO_URL")
            db_name = cls._require_env("MONGO_DB_NAME")

            # Initialize the MongoDB client.
            client = MongoClient(mongo_url)

            # Select the configured database.
            db = client[db_name]

            logger.info(f"MongoDB client initialized (db={db_name})")

            # Return the database handle.
            return db
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"MongoDB client creation failed: {e}")
            raise ConnectionError(f"MongoDB connection failed: {e}") from e




if __name__ == "__main__":
    storage_client = StorageClients.get_milvus_client()
    print(storage_client)
