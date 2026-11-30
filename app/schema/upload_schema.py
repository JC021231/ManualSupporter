from typing import List, Dict

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    # Response to an upload request.
    message: str = Field(..., description='Response message')
    task_id: str = Field(..., description='Task ID')

class TaskStatusResponse(BaseModel):
    # Response to a task status request.
    status: str = Field(..., description='Task status')
    done_list: List[str] = Field(..., description='Completed steps')
    running_list: List[str] = Field(..., description='Running steps')
    durations: Dict[str, float] = Field(default={}, description='Duration of each step in seconds')
