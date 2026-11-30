import asyncio
import os
from typing import Union

import uvicorn
from fastapi import FastAPI, UploadFile, BackgroundTasks, Request, HTTPException
from fastapi.params import Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse

from knowledge.core.dependencies import get_upload_service, get_query_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.query_schema import QueryRequest, StreamSubmitResponse, QueryResponse
from knowledge.schema.upload_schema import UploadResponse, TaskStatusResponse
from knowledge.service.query_service import QueryService
from knowledge.service.upload_service import UploadService
from knowledge.utils.sse_util import create_sse_queue, sse_generator
from knowledge.utils.task_util import get_task_info


def create_api():
    """
    Create the FastAPI application.
    Returns:
    The configured application.
    """
    fast_API = FastAPI(description='Shopkeeper Knowledge Base Query', version='v0.1')

    # Configure CORS.
    fast_API.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],        # Allow browser requests from any origin.
        allow_credentials=False,
        allow_methods=['*'],
        allow_headers=['*'],
    )

    # Mount the frontend assets.
    page_dir = get_front_page_dir()
    if page_dir and os.path.exists(page_dir):
        fast_API.mount('/front', StaticFiles(directory=page_dir))

    # Register API routes.
    register_router(fast_API)

    # Return the configured application.
    return fast_API

def register_router(fast_API):
    @fast_API.post('/query')
    # FastAPI validates the JSON body against QueryRequest.
    async def query(request: QueryRequest,
                    background_tasks: BackgroundTasks,
                    service: QueryService=Depends(get_query_service)
                    ) -> Union[StreamSubmitResponse, QueryResponse]:
        """
        Handle a query request.
        Args:
            request: The validated query payload.
            background_tasks: FastAPI's background task manager.
            service: The query service.
        Returns:
        """

        # Reuse the session ID or create one.
        session_id = request.session_id or service.generate_session_id()

        # Allocate a task ID.
        task_id = service.generate_task_id()

        # Select the response mode.
        # Streaming requests run in the background.
        if request.is_stream:
            # Register an SSE queue for this task.
            create_sse_queue(task_id=task_id)
            # Schedule execution of the query graph.
            background_tasks.add_task(service.run_query_graph,
                                      session_id=session_id,
                                      task_id=task_id,
                                      query=request.query,
                                      is_stream=request.is_stream)
            return StreamSubmitResponse(message="Query submitted", session_id=session_id, task_id=task_id)

        # Run non-streaming queries without blocking the event loop.
        else:
            # Run the query pipeline in the executor.
            # Use the server's current event loop.
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, service.run_query_graph, session_id, task_id, request.query,
                                       request.is_stream)
            # Read the answer from the task result.
            answer = service.get_task_result(task_id)
            # Return the complete query result.
            return QueryResponse(message="Query completed", session_id=session_id, answer=answer)

    @fast_API.get("/stream/{task_id}")
    async def stream(task_id: str, request: Request) -> StreamingResponse:
        """
        Stream server-sent events for the requested task.
        The generator yields events as results become available.
        Each frame contains event and data fields followed by a blank line.
        Args:
            task_id: The ID of the streaming task.
            request: The incoming request, used to detect disconnection.

        Returns:

        """
        # Pass the event generator to the streaming response.
        return StreamingResponse(content=sse_generator(task_id, request), media_type="text/event-stream")


    @fast_API.get("/history/{session_id}")
    async def get_history(
            session_id: str, limit: int = 50,
            service: QueryService = Depends(get_query_service),
    ):
        try:
            items = service.get_history(session_id, limit)
            return {"session_id": session_id, "items": items}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"history error: {e}")

    @fast_API.delete("/history/{session_id}")
    async def clear_chat_history(
            session_id: str,
            service: QueryService = Depends(get_query_service),
    ):
        count = service.clear_history(session_id)
        return {"message": "History cleared", "deleted_count": count}


if __name__ =="__main__":
    uvicorn.run(app=create_api(), host='0.0.0.0', port=8000, log_level='info')
