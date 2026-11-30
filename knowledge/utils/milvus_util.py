import os
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from dotenv import load_dotenv

load_dotenv()

from typing import Optional, List, Tuple, Any, Dict
from pymilvus import MilvusClient, WeightedRanker, AnnSearchRequest

milvus_client: Optional[MilvusClient] = None


# ------------------------------------------------------------------
# Build hybrid search requests.
# ------------------------------------------------------------------
def create_hybrid_search_requests(dense_vector,
                                  sparse_vector,
                                  dense_params=None,
                                  sparse_params=None,
                                  expr=None,
                                  expr_params=None,
                                  limit=5) -> List[AnnSearchRequest]:
    """
    Create the dense and sparse search requests for a hybrid search.

    :param dense_vector: Dense query vector.
    :param sparse_vector: Sparse query vector.
    :param dense_params: Optional dense search parameters.
    :param sparse_params: Optional sparse search parameters.
    :param expr: Optional filter expression.
    :param expr_params: Optional values for the filter expression.
    :param limit: Result limit per request. Defaults to 5.
    :return: The dense and sparse search requests.
    :raises ValueError: A vector argument is invalid.
    :raises RuntimeError: The requests could not be created.
    """
    if dense_vector is None or sparse_vector is None:
        raise ValueError("dense_vector and sparse_vector are required")

    try:
        # Apply the default search parameters.
        if dense_params is None:
            dense_params = {"metric_type": "COSINE"}
        if sparse_params is None:
            sparse_params = {"metric_type": "IP"}

        # Build the dense search request.
        dense_req = AnnSearchRequest(
            data=[dense_vector],
            anns_field="dense_vector",
            param=dense_params,
            expr=expr,  # Milvus filter expression.
            expr_params=expr_params,
            limit=limit
        )

        # Build the sparse search request.
        sparse_req = AnnSearchRequest(
            data=[sparse_vector],
            anns_field="sparse_vector",
            param=sparse_params,
            expr=expr,
            expr_params=expr_params,
            limit=limit
        )

        return [dense_req, sparse_req]
    except Exception as e:
        raise RuntimeError(f"Could not build hybrid search requests: {e}") from e


# ------------------------------------------------------------------
# Run a hybrid search.
# ------------------------------------------------------------------
def execute_hybrid_search_query(milvus_client: MilvusClient,
                                collection_name,
                                search_requests,
                                ranker_weights=(0.5, 0.5),
                                norm_score=True,
                                limit=5,
                                output_fields=None,
                                search_params=None):
    """
    Execute a hybrid search in Milvus.

    :param milvus_client: The Milvus client.
    :param collection_name: The target collection.
    :param search_requests: The requests to combine, typically dense and sparse.
    :param ranker_weights: Weights for the requests. Defaults to (0.5, 0.5).
    :param norm_score: Whether to normalize scores. Defaults to True.
    :param limit: Maximum hits per query. Defaults to 5.
    :param output_fields: Optional output fields.
    :param search_params: Optional search parameters.
    :return: Search results.
    :raises ValueError: A search argument is invalid.
    :raises RuntimeError: The search failed.
    """
    if milvus_client is None:
        raise ValueError("milvus_client is required")
    if search_requests is None or len(search_requests) == 0:
        raise ValueError("search_requests must not be empty")

    try:
        # Create the weighted ranker.
        rerank = WeightedRanker(ranker_weights[0], ranker_weights[1], norm_score=norm_score)

        # Supply the default output fields.
        if output_fields is None:
            output_fields = ["item_name"]

        # Execute the search.
        res = milvus_client.hybrid_search(
            collection_name=collection_name,
            reqs=search_requests,
            ranker=rerank,
            limit=limit,
            output_fields=output_fields,
            search_params=search_params
        )

        # Count the hits across all queries.
        total_hits = sum(len(hits) for hits in res) if res else 0
        logger.info(f"Milvus hybrid search returned {total_hits} hits across {len(res) if res else 0} queries")
        return res
    except Exception as e:
        raise RuntimeError(f"Milvus hybrid search failed (collection={collection_name}): {e}") from e


def item_names_filter(item_names: List[str]) -> Tuple[str, Dict[str, Any]]:
    expr = "item_name in {item_names}"
    expr_params = {"item_names": item_names}
    return expr, expr_params
