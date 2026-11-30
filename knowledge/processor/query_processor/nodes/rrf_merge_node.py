from typing import List, Tuple, Dict, Any

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState


class RRFMergeNode(BaseNode):
    name = 'rrf_merge_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # Read both local retrieval result lists.
        embedding_chunks = state.get('embedding_chunks') or []
        hyde_embedding_chunks = state.get('hyde_embedding_chunks') or []

        # Assign each retrieval branch a weight.
        search_result_weight = {
            'embedding_chunks': (self._validate_search_result(embedding_chunks), 1.0),
            'hyde_embedding_chunks': (self._validate_search_result(hyde_embedding_chunks), 1.0),
        }

        # Collect the results and weights.
        rrf_inputs = list(search_result_weight.values())

        # Fuse the ranked lists with reciprocal rank fusion.
        merged_rrf_results: List[Tuple[Dict[str, Any], float]] = self._merge_rrf_docs(rrf_inputs, self.config.rrf_k, self.config.rrf_max_results)

        # Extract the chunks in fused rank order.
        merged_rrf = [rrf_res for rrf_res, _ in merged_rrf_results]

        # Save the ranked chunks in state.
        state['rrf_chunks'] = merged_rrf

        # Return the updated state.
        return state

    def _merge_rrf_docs(self, rrf_inputs: List[Tuple[List[Dict[str, Any]], float]], rrf_k: int, rrf_max_results: int) -> List[Tuple[Dict[str, Any], float]]:
        """
        Score results from several retrieval branches using reciprocal rank fusion.
        Each branch contributes its weight divided by k plus the rank.
        Args:
            rrf_inputs: Ranked retrieval results and their weights.
            rrf_k: The rank smoothing constant.
            rrf_max_results: Maximum number of results to return.

        Returns:
           Retrieved chunks with their fused scores.
           Each tuple contains a chunk and its score.
        """
        trunk_score = {}
        trunk_data = {}  # Map chunk IDs to their records.

        # Iterate over the retrieval branches.
        for search_result, weight in rrf_inputs:

            # Read each ranked hit from the branch.
            for rank, entity in enumerate(search_result, 1):

                # Get the chunk ID.
                trunk_id = entity.get('trunk_id')

                # Skip hits without a chunk ID.
                if not trunk_id:
                    continue

                # Add this branch's contribution to the chunk score.
                trunk_score[trunk_id] = trunk_score.get(trunk_id, float(0)) + weight / (rrf_k + rank)

                # Store one record for each chunk.
                trunk_data.setdefault(trunk_id, entity)  # Deduplicate by chunk ID.

        # Rank chunks by their accumulated scores.
        final_rrf_result = sorted([(trunk_data.get(trunk_id), score) for trunk_id, score in trunk_score.items()],
                                  key=lambda x: x[1], reverse=True)

        # Return the requested number of hits.
        return final_rrf_result[:rrf_max_results] if rrf_max_results else final_rrf_result




















    def _validate_search_result(self, search_result: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Validate the result list from a retrieval branch.
        Args:
            search_result:

        Returns:
            A list containing each valid hit's entity.
        """

        # Return early for an empty result list.
        if not search_result:
            return []

        # Inspect each hit.
        search_results = []
        for res in search_result:

            # Skip invalid hit records.
            if not res or not isinstance(res, dict):
                continue

            # Extract the entity.
            entity = res.get('entity')

            # Keep valid entities only.
            if not entity or not isinstance(entity, dict):
                continue

            search_results.append(entity)

        return search_results
