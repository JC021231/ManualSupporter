from functools import cache

from knowledge.service.query_service import QueryService
from knowledge.service.upload_service import UploadService


@cache   # Reuse the service instance across requests.
def get_upload_service():
    return UploadService()

@cache
def get_query_service():
    return QueryService()
