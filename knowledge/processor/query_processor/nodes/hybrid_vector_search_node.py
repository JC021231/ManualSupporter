from typing import Tuple, List


from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.exceptions import StateFieldError
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.utils.clients.ai_clients import AIClients
from knowledge.utils.clients.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, item_names_filter, execute_hybrid_search_query


class HybridVectorSearchNode(BaseNode):
    name = 'hybrid_vector_search_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        rewritten_query, item_names =  self._validate_state(state)

        # Get the embedding model.
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f'Could not initialize the embedding model: {e}')
            return {}

        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f'Could not initialize the Milvus client: {e}')
            return {}

        # Embed the rewritten query.
        try:
            embedded_query = generate_bge_m3_hybrid_vectors(bge_m3_client, [rewritten_query])
        except Exception as e:
            self.logger.error(f'Could not embed the question: {e}')
            return {}

        try:
            # Build dense and sparse search requests.
            expr, expr_params = item_names_filter(item_names)
            hybrid_search_req = create_hybrid_search_requests(dense_vector=embedded_query['dense'][0],
                                                              sparse_vector=embedded_query['sparse'][0],
                                                              expr=expr,
                                                              expr_params=expr_params,
                                                              limit=5
                                                              )
            # Run the hybrid search.
            hybrid_search_res = execute_hybrid_search_query(milvus_client=milvus_client,
                                                            collection_name=self.config.chunks_collection,
                                                            search_requests=hybrid_search_req,
                                                            ranker_weights=(0.5, 0.5),
                                                            norm_score=True,
                                                            limit=5,
                                                            output_fields=["trunk_id", "body", "item_name", 'title']
                                                            )
            # Store the returned hits in state.
            if not hybrid_search_res or not hybrid_search_res[0]:
                return {}

            # state['embedding_chunks'] = hybrid_search_res[0]
            return {'embedding_chunks': hybrid_search_res[0]}
        except Exception as e:
            self.logger.error(f"Hybrid retrieval failed for {rewritten_query}: {str(e)}")
            return {}



    def _validate_state(self, state: QueryGraphState) -> Tuple[str, List[str]]:
        # Read the rewritten question.
        rewritten_query = state.get('rewritten_query')

        # Read the product names.
        item_names = state.get('item_names')

        # Validate the search inputs.
        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name='rewritten_query', expected_type=str)

        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name='item_names', expected_type=list)

        return rewritten_query, item_names



if __name__ == "__main__":

    mock_state = {
        "rewritten_query": "RS-12 数字万用表如何测量直流电压？",
        "item_names": ["RS PRO RS-12 数字万用表"],
    }

    node = HybridVectorSearchNode()
    result = node.process(mock_state)

    chunks = result.get("embedding_chunks", [])
