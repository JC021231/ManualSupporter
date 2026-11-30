from functools import cache

from app.service.query_service import QueryService
from app.service.upload_service import UploadService


@cache   # Reuse the service instance across requests.
def get_upload_service():
    return UploadService()

@cache
def get_query_service():
    return QueryService()
