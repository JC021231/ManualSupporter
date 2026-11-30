import logging
from typing import List, Dict, Any
from datetime import datetime
from bson import ObjectId
from pymongo.collection import Collection
from pymongo import DESCENDING

from knowledge.utils.clients.storage_clients import StorageClients

logger = logging.getLogger(__name__)


def _get_collection() -> Collection:
    """Get the chat_message collection."""
    return StorageClients.get_mongo_db()["chat_message"]  # MongoDB collection name.


def save_chat_message(
        session_id: str,
        role: str,
        text: str,
        rewritten_query: str = "",
        item_names: List[str] = None,
        message_id: str = None,
) -> str:
    """
    Write a chat message to MongoDB.
    Insert a new record when message_id is absent, or update the existing record.
    Args:
        session_id:
        role:
        text:
        rewritten_query:
        item_names:
        message_id:

    Returns:

    """
    ts = datetime.now().timestamp()

    # Build the message document.
    document = {
        "session_id": session_id,  # Conversation ID.
        "role": role,  # Message role.
        "text": text,  # Message text.
        "rewritten_query": rewritten_query,  # Rewritten query.
        "item_names": item_names or [],  # Product names.
        "ts": ts,  # Timestamp.
    }

    # Resolve the MongoDB collection.
    collection = _get_collection()
    if message_id:
        collection.update_one(
            {"_id": ObjectId(message_id)},
            {"$set": document},
        )
        return message_id
    else:
        result = collection.insert_one(document)
        return str(result.inserted_id)


def get_recent_messages(session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """

    Returns:
        List[Dict[str, Any]]:
    """
    try:
        cursor = (
            _get_collection()
            .find({"session_id": session_id})
            .sort("ts", DESCENDING)
            .limit(limit)
        )
        record = list(cursor)
        record.reverse()
        return record
    except Exception as e:
        logger.error(f"Error getting recent messages: {e}")
        return []


def clear_history(session_id: str) -> int:
    try:
        result = _get_collection().delete_many({"session_id": session_id})
        logger.info(f"Deleted {result.deleted_count} messages for session {session_id}")
        return result.deleted_count
    except Exception as e:
        logger.error(f"Error clearing history for session {session_id}: {e}")
        return 0
