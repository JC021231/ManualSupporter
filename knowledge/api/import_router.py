import os

import uvicorn
from fastapi import FastAPI, UploadFile, BackgroundTasks
from fastapi.params import Depends
from starlette.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles

from knowledge.core.dependencies import get_upload_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import UploadResponse, TaskStatusResponse
from knowledge.service.upload_service import UploadService
from knowledge.utils.task_util import get_task_info


def create_api():
    """
    Create the FastAPI application.
    Returns:
    The configured application.
    """
    fast_API = FastAPI(description='Shopkeeper Document Import', version='v0.1')

    # Configure CORS.
    fast_API.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],  # Allow browser requests from any origin.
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
    # Accept a document upload.
    @fast_API.post('/upload', response_model=UploadResponse)
    def upload_file_endpoint(file: UploadFile,
                             background_task: BackgroundTasks,
                             upload_service: UploadService = Depends(get_upload_service)  # Inject the upload service.
                             ):
        # Save the upload to local staging and MinIO.
        task_id, import_file_path, file_dir = upload_service.process_uploaded_file(file)

        # Run the import graph in the background.
        background_task.add_task(upload_service.run_import_graph, task_id, import_file_path, file_dir)

        # Return the upload confirmation.
        return UploadResponse(message=f'Uploaded {file.filename} successfully', task_id=task_id)

    # Expose task progress for polling.
    @fast_API.get('/status/{task_id}')
    def get_status_endpoint(task_id: str):
        """
        Return the current status of the requested task.
        Returns:

        """
        task_info = get_task_info(task_id)

        return TaskStatusResponse(**task_info)


if __name__ == "__main__":
    uvicorn.run(app=create_api(), host='0.0.0.0', port=8000, log_level='info')
