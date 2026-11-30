import asyncio
import json
import logging
import queue
from typing import Dict, Any, Optional, AsyncGenerator
from fastapi import Request


class SSEEvent:
    PROGRESS = "progress"  # Task step progress.
    DELTA = "delta"  # Incremental model output.
    FINAL = "final"  # Complete answer.


# In-memory queues for streaming tasks.
# Key: task_id, Value: queue.Queue
_task_stream: Dict[str, queue.Queue] = {}


def get_sse_queue(task_id: str) -> Optional[queue.Queue]:
    """Get the queue for a task."""
    return _task_stream.get(task_id)


def create_sse_queue(task_id: str) -> queue.Queue:
    """Create and register an SSE queue."""
    # Create the task queue.
    q = queue.Queue()
    _task_stream[task_id] = q
    return q


def remove_sse_queue(task_id: str):
    """Remove the queue for a task.
    A missing task ID returns None.
    """
    _task_stream.pop(task_id, None)


def _sse_pack(event: str, data: Dict[str, Any]) -> str:
    """Format an SSE frame."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def push_sse_event(task_id: str, event: str, data: Dict[str, Any]):
    """
    Push an event to the SSE queue for the given task ID.
    """
    # Find the SSE queue.
    stream_queue = get_sse_queue(task_id)

    # Only enqueue events for registered tasks.
    if stream_queue:
        # Put the event on the queue.
        stream_queue.put({"event": event, "data": data})


async def sse_generator(task_id: str, request: Request) -> AsyncGenerator:
    """
    Consume and stream the results of a background task.
    1. Read the next result from the task queue.
    2. Encode the event type and payload as an SSE frame.
    3. Yield the frame to the response.
    Args:
        task_id: The task ID.

    Returns:
        AsyncGenerator: An asynchronous generator of SSE frames.

    """

    # Resolve the queue by task ID.
    sse_queue = _task_stream.get(task_id)

    # Handle a missing queue.
    if sse_queue is None:
        return

    loop = asyncio.get_event_loop()

    # Poll for events until the stream closes.
    try:
        while True:

            # Check whether the client has disconnected.
            if await request.is_disconnected():
                return
            try:
                # Keep the blocking queue read off the event loop.
                msg = await loop.run_in_executor(None, sse_queue.get, True, 1)
                # Read the event type.
                event_type = msg.get('event')
                # Read the event payload.
                event_data = msg.get('data')
                # Send the encoded event frame.
                yield _sse_pack(event_type, event_data)  # Yield the frame to the response.
            except queue.Empty:
                logging.info(f"Waiting for the next event")
                continue
    except  (ConnectionResetError, BrokenPipeError) as e:
        # The client closed the window or disconnected.
        return

    except asyncio.CancelledError:
        # Propagate server-side coroutine cancellation.
        raise
    finally:
        remove_sse_queue(task_id)
