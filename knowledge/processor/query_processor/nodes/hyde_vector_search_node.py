from typing import Tuple, List, Optional

from langchain_core.messages import SystemMessage, HumanMessage

from knowledge.processor.query_processor.base import BaseNode
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.processor.query_processor.exceptions import StateFieldError
from knowledge.prompt.query_prompt import HYDE_USER_PROMPT_TEMPLATE
from knowledge.utils.clients.ai_clients import AIClients
from knowledge.utils.clients.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import item_names_filter, create_hybrid_search_requests, execute_hybrid_search_query


class HyDEVectorSearchNode(BaseNode):
    name = 'hyde_vector_search_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # Validate search inputs.
        rewritten_query, item_names = self._validate_state(state)

        # Generate a hypothetical answer as a retrieval query.
        hy_document = self._generate_hy_document(rewritten_query, item_names)

        # Skip retrieval if no hypothetical answer was produced.
        if hy_document is None:
            return {}

        # Get the embedding model.
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f"Could not initialize the BGE-M3 embedding model: {str(e)}")
            return {}

        # Get the Milvus client.
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f"Could not initialize the Milvus client: {str(e)}")
            return {}

        # Embed the hypothetical document.
        try:
            embed_hy_vector = generate_bge_m3_hybrid_vectors(bge_m3_client, [f"{rewritten_query}\n{hy_document}"])
        except Exception as e:
            self.logger.error(f"Could not embed hypothetical document {hy_document}: {str(e)}")
            return {}

        # Search Milvus using the hypothetical document.
        try:
            # Build the hybrid search requests with the product filter.
            expr, expr_params = item_names_filter(item_names)
            hybrid_search_req = create_hybrid_search_requests(dense_vector=embed_hy_vector['dense'][0],
                                                              sparse_vector=embed_hy_vector['sparse'][0],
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
                                                        output_fields=["trunk_id", "body", "item_name",
                                                                       'title']
                                                        )

            if not hybrid_search_res or not hybrid_search_res[0]:
                return {}

            # Store the retrieved chunks in state.
            return {"hyde_embedding_chunks": hybrid_search_res[0]}

        except Exception as e:
            self.logger.error(
                f"Hybrid retrieval failed for {rewritten_query} using hypothetical document {hy_document}: {str(e)}")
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

    def _generate_hy_document(self, rewritten_query, item_names) -> Optional[str]:
        """
        Generate a hypothetical document for retrieval.
        Args:
            rewritten_query:
            item_names:

        Returns:
        """
        # Get the language model client.
        try:
            llm_client = AIClients.get_llm_client()
        except ConnectionError as e:
            self.logger.error(f"Could not initialize the language model client: {str(e)}")
            return None

        # Prepare the prompt messages.
        # Set the system prompt.
        system_prompt = f"你是一位{item_names}方面的技术文档领域的专家，主要擅长编写技术文档、操作手册、文档规格说明"
        # Format the user prompt.
        user_prompt = HYDE_USER_PROMPT_TEMPLATE.format(item_names=item_names, rewritten_query=rewritten_query)

        # Call the language model.
        try:
            llm_response = llm_client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])
        except Exception as e:
            self.logger.error(f"Could not generate a hypothetical document for {item_names}: {str(e)}")
            return None

        # Handle an empty response.
        if not llm_response.content.strip():
            return None

        # Return the hypothetical document.
        return llm_response.content.strip()


if __name__ == "__main__":

    mock_state = {
        "rewritten_query": "RS-12 数字万用表如何测量直流电压？",
        "item_names": ["RS PRO RS-12 数字万用表"],
    }

    node = HyDEVectorSearchNode()
    result = node.process(mock_state)

    chunks = result.get("hyde_embedding_chunks", [])
    print(chunks)
