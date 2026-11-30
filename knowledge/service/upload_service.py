import logging
import shutil
from datetime import datetime
import os.path
from pathlib import Path

from fastapi import FastAPI, UploadFile, BackgroundTasks
import uuid

from knowledge.core.paths import get_local_base_dir
from knowledge.processor.import_processor.exceptions import FileProcessingError
from knowledge.processor.import_processor.main_graph import import_app
from knowledge.utils.clients.storage_clients import StorageClients
from knowledge.utils.task_util import update_task_status, TASK_STATUS_PROCESSING, TASK_STATUS_FAILED, \
    TASK_STATUS_COMPLETED, add_running_task, add_done_task

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UploadService:
    """
    Stage uploads and run the document import workflow.
    """
    def run_import_graph(self, task_id, import_file_path, file_dir):
        graph_state = {
            'task_id': task_id,
            'import_file_path': import_file_path,
            'file_dir': file_dir,
        }
        # Mark the task as processing.
        update_task_status(task_id, TASK_STATUS_PROCESSING)

        # Run the import graph.
        try:
            for event in import_app.stream(graph_state):
                for key, value in event.items():    # Each event contains a node name and its state update.
                    logger.info(f'Running import node: {key}')
            update_task_status(task_id, TASK_STATUS_COMPLETED)
        except Exception as e:
            logger.error(f'Import task {task_id} failed: {e}')
            update_task_status(task_id, TASK_STATUS_FAILED)




    def process_uploaded_file(self, file: UploadFile):
        """
        Stage the upload locally and persist it in MinIO.
        Returns:
        """

        task_id = str(uuid.uuid4().hex[8:])      # Use the trailing 24 characters of a UUID.
        add_running_task(task_id, 'upload_file')

        # Use a date-based staging directory.
        base_dir  = os.path.join(get_local_base_dir(), datetime.now().strftime("%Y%m%d"))

        # Create a task-specific directory under the date directory.
        file_dir = os.path.join(base_dir, task_id)
        if not Path(base_dir).exists():
            os.mkdir(base_dir)
        if not Path(file_dir).exists():
            os.mkdir(file_dir)

        # Build the local file path.
        import_file_path = os.path.join(file_dir, file.filename)

        # Save the upload to disk.
        self.save_upload_file_to_local(file, import_file_path)

        # Save a copy in MinIO.
        self.save_upload_file_to_minIO(file, import_file_path)

        add_done_task(task_id, 'upload_file')
        # Return the task ID and staging paths.
        return task_id, import_file_path, file_dir



    def save_upload_file_to_local(self, file, import_file_path):
        """
        Save the upload to a local staging directory.
        Args:
            file: The uploaded file.

        Returns:

        """
        # Write the upload to disk.
        try:
            with open(import_file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
        except IOError as e:
            logger.info(f'Could not save {file.filename} to the staging directory: {e}')
            raise FileProcessingError(message=f'Could not save {file.filename} to the staging directory: {e}')

    def save_upload_file_to_minIO(self, file, import_file_path):
        """
        Copy a staged upload to MinIO.
        Args:
            file:
            import_file_path:

        Returns:

        """
        try:
            minio_client = StorageClients.get_minio_client()
        except ConnectionError as e:
            logger.error(f'Could not initialize the MinIO client: {e}')
            return

        # Upload the staged file.
        bucket_name = os.getenv("MINIO_BUCKET_NAME")
        object_name = f'origin_files/{datetime.now().strftime("%Y%m%d")}/{file.filename}'
        try:
            minio_object = minio_client.fput_object(bucket_name, object_name, import_file_path)
        except Exception as e:
            logger.error(f'Failed to upload {file.filename} to MinIO: {e}')
            return
