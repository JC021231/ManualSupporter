"""API schemas for knowledge base queries."""

from typing import Optional, List
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., description="Question to answer")
    session_id: Optional[str] = Field(None, description="Session ID. One is generated when omitted.")
    is_stream: bool = Field(False, description="Whether to stream the response")


class QueryResponse(BaseModel):
    message: str = Field(..., description="Response message")
    session_id: str = Field(..., description="Session ID")
    answer: str = Field("", description="Generated answer")


class StreamSubmitResponse(BaseModel):
    message: str = Field(..., description="Response message")
    session_id: str = Field(..., description="Session ID")
    task_id: str = Field(..., description="Task ID used to open the event stream")


class HistoryItem(BaseModel):
    id: str = Field("", alias="_id")
    session_id: str = ""
    role: str = ""
    text: str = ""
    rewritten_query: str = ""
    item_names: List[str] = Field(default=list)
    ts: Optional[float] = None


class HistoryResponse(BaseModel):
    session_id: str
    items: List[HistoryItem]
