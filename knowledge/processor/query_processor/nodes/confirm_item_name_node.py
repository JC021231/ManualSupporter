import json
import re
from json import JSONDecodeError
from typing import Optional, Any, Dict, List, Tuple

from langchain_core.messages import SystemMessage, HumanMessage
from openai.types.evals.runs import output_item_retrieve_response

from knowledge.processor.import_processor.base import BaseNode, T
from knowledge.processor.import_processor.config import ImportConfig
from knowledge.processor.query_processor.config import get_config
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.prompt.query_prompt import ITEM_NAME_USER_EXTRACT_TEMPLATE
from knowledge.utils.clients.ai_clients import AIClients

import logging

from knowledge.utils.clients.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from knowledge.utils.mongo_history_util import get_recent_messages

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _ItemNameExtractor():
    def extract_item_name(self, original_query, history) -> Dict[str, Any]:
        # Initialize the model response.
        pre_llm_result = {"item_names": [],
                          "rewritten_query": original_query}

        # Get the language model client.
        try:
            llm_client = AIClients.get_llm_client()
        except ConnectionError as e:
            logger.error(f'Could not initialize the language model client: {e}')
            return pre_llm_result

        # Build the prompt messages.
        system_prompt = '您是一名商品名提取专家，请从用户的问题以及历史对话中按照要求提取商品名'
        human_prompt = ITEM_NAME_USER_EXTRACT_TEMPLATE.format(history_text=history.strip() if history else '暂无历史对话',
                                                             query=original_query)

        messages = [SystemMessage(system_prompt),
                    HumanMessage(human_prompt)]

        # Call the language model.
        llm_response = llm_client.invoke(input=messages, response_format={'type': 'json_object'})
        llm_content = llm_response.content
        if not llm_content:
            return pre_llm_result

        # Strip any Markdown code fence surrounding the JSON.
        cleaned_content = re.sub(r"^```(?:json)?\s*", '', llm_content.strip())
        cleaned_content = re.sub(r"\s*```$", "", cleaned_content)

        # Decode the JSON response.
        try:
            llm_content_json = json.loads(cleaned_content)
        except JSONDecodeError as e:
            logger.error(f'Could not decode the language model response {llm_content}: {e}')
            return pre_llm_result

        # Return the extracted values.
        if not llm_content_json.get('rewritten_query'):
            llm_content_json['rewritten_query'] = original_query
        return llm_content_json


class _ItemNameAligner():

    def __init__(self):
        self.config = get_config()

    def search_and_align(self, item_names: List[str]) -> Tuple[List[str], List[str]]:
        """
            Match extracted product names to the catalog and return confirmed names or possible matches.
            Args:
                item_names: Product names extracted by the language model.
            Returns:
        """

        # Search the catalog with dense and sparse vectors.
        search_result: List[Dict[str,Any]] = self._search_vector(item_names)
        if not search_result:
            return [], []
        # Match extracted names to the catalog results.
        confirmed, options = self._align(search_result)

        # Filter the confirmed matches again.
        if len(confirmed) > 1:
            confirmed = self._confirmed_filter(confirmed, search_result)

        return confirmed, options



    def _search_vector(self, item_names: List):
        """
        Search Milvus for each product name extracted by the model.
        Args:
            item_names: The product names extracted by the language model.

        Returns:
            Dict[str, Any]:
                Example: {"extracted_name": "Product A", "matches": [first_hit, second_hit]}
                Each matches entry is a vector search hit.
        """

        final_search_result = []

        # Get the Milvus client.
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            logger.error(f'Could not initialize the Milvus client: {e}')
            return []

        # Get the embedding model.
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            logger.error(f'Could not initialize the BGE-M3 embedding model: {e}')
            return []

        # Embed the extracted product names.
        try:
            embedded_result = generate_bge_m3_hybrid_vectors(bge_m3_client, item_names)
        except Exception as e:
            logger.error(f'BGE-M3 could not embed the product names: {e}')
            return []

        #ITEM_NAME_COLLECTION
        # Search the catalog with dense and sparse vectors.
        # Milvus combines the search requests using the weighted ranker.
        for index, item_name in enumerate(item_names):
            # Build the approximate nearest neighbor search requests.
            requests: List = create_hybrid_search_requests(embedded_result['dense'][index],
                                          embedded_result['sparse'][index],)
            # Execute the hybrid search.
            hybrid_search_result = execute_hybrid_search_query(milvus_client, self.config.item_name_collection,
                                                               requests,
                                                               (0.5, 0.5),
                                                               True,
                                                               5,
                                                               ['item_name'])
            # Read the matches from the response.
            matches = [{"score": item_search_res['distance'], "item_name": item_search_res['entity']['item_name']}
                       for item_search_res in
                       (hybrid_search_result[0] if hybrid_search_result else [])]

            # Associate the matches with the extracted name.
            final_search_result.append({
                "extracted_name": item_name,
                "matches": matches
            })

        return final_search_result


    def _align(self, search_result: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        """
        Match extracted product names to catalog entries.
        The configured confidence thresholds determine how a match is handled.
        High-confidence matches are eligible for confirmation.
        Medium-confidence matches can become options for the user.
        Low-confidence matches are discarded.
        The defaults use 0.75 for high confidence and 0.45 for medium confidence.
        Prefer an exact name among high-confidence matches.
        Rank the remaining high-confidence matches by score.
                Keep a limited number of medium-confidence options.
        TODO: Tune confidence thresholds against representative queries.
             Evaluate the full retrieval workflow with labeled product names and a range of thresholds.

        Keep each confirmed name unique for downstream retrieval.
        Keep each option unique for the clarification message.
        Exclude options that already appear among confirmed names.
        Apply the confidence thresholds before adding an option.
        An eligible name can be confirmed even if it previously appeared as an option.
                                The final filtering step removes overlapping options.
        Args:
            search_result: The vector search results.
        Returns:
            The confirmed catalog names and the possible matches.
        """
        confirmed = []
        options = []

        for one_result in search_result:
            # Read the name extracted by the language model.
            llm_extract_item_name = one_result.get('extracted_name')

            # Read the search hits for this name.
            item_name_matches = one_result.get('matches')

            # Collect high-confidence matches.
            high = [h for h in item_name_matches if h.get('score') > self.config.item_name_high_confidence]

            # Handle high-confidence hits first.
            if high:
                # Check for an exact match with the extracted name.
                extract = next((h for h in high if h.get('item_name') == llm_extract_item_name), None)

                if extract:  # Prefer an exact catalog name.
                    picked = extract.get('item_name')
                    if picked not in confirmed:  # Keep each confirmed name unique.
                        confirmed.append(picked)
                elif len(high) == 1:
                    picked = high[0]['item_name']
                    if picked not in confirmed:
                        confirmed.append(picked)
                else:
                    # Sort high-confidence hits by score.
                    sorted_high = sorted(high, key=lambda h: h["score"], reverse=True)
                    top_score = sorted_high[0]['score']
                    if top_score - sorted_high[1]['score'] >= self.config.item_name_score_gap:
                        picked = sorted_high[0]['item_name']
                        if picked not in confirmed:
                            confirmed.append(picked)
                    else:
                        for h in high[:self.config.item_name_max_options]:
                            picked = h.get('item_name')
                            if picked not in options and picked not in confirmed:
                                options.append(picked)

            # Check for viable medium-confidence matches.
            else:
                mid = [m for m in item_name_matches if
                       self.config.item_name_high_confidence >= m['score'] >= self.config.item_name_mid_confidence
                       and m.get('item_name') not in options
                       and m.get('item_name') not in confirmed]
                if mid:
                    sorted_mid = sorted(mid, key=lambda m: m["score"], reverse=True)
                    for m in sorted_mid[:self.config.item_name_max_options]:
                        options.append(m)  # Keep only the configured number of options per name.
        if options:
            sorted_options = sorted(options, key=lambda o: o['score'], reverse=True)
            options = [o['item_name'] for o in sorted_options]
        return confirmed, options[:self.config.item_name_max_options]

    def _confirmed_filter(self, confirmed, search_result):
        """
        Example query: RS12 and RS13 digital multimeters.
        RS12 digital multimeter: 0.90
        Multimeter: 0.71
        RS13 digital multimeter: 0.88
        The score gap can remove the generic multimeter match.
        Args:
            confirmed:
            search_result:[]
        Returns:
        """

        # Track the highest score observed for each product.
        item_name_score = {}
        for search_result in search_result:
            matches = search_result.get('matches', [])
            for m in matches:
                score = m.get('score', 0)
                item_name = m.get('item_name')
                if item_name in confirmed:
                    item_name_score[item_name] = max(item_name_score.get(item_name, 0), score)

        # Keep the original list when there are no usable scores.
        if not item_name_score:
            return confirmed

        # Keep names within the configured gap of the top score.
        max_score = max(item_name_score.values())
        return [name for name, score in item_name_score.items()
                if max_score - score <= self.config.item_name_score_gap]





class ConfirmItemNameNode(BaseNode):
    name = 'confirm_item_name_node'

    def __init__(self, config: Optional[ImportConfig] = None):
        super().__init__(config)
        self.extractor = _ItemNameExtractor()
        self.aligner = _ItemNameAligner()

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        Identify the products in a question and route the query.
        1. Use the language model to extract product names and rewrite the question.
        Match extracted names to Milvus catalog entries when names are available.
        Handle missing names without running catalog retrieval.
        2. Use catalog names so downstream searches can filter against document metadata.
        Milvus stores the same catalog names on their associated chunks.
        3. Decide whether to retrieve documents or ask for clarification.

        The confirmed and possible matches determine the response.
        Confirmed catalog names enable retrieval.
        Possible matches can be shown to the user for clarification.

        Leave the answer empty to run the retrieval branches.
        Collect retrieval results from the separate branches.
        Fuse and rerank the results before sending context to the language model.
        The answer node writes the result to state.
        Set the answer immediately when clarification is required.
        If possible matches exist, present them to the user.
        Otherwise ask the user for a more specific product name or model.
        """

        # Read the original question.
        original_query = state.get('original_query')

        # Get recent conversation history from MongoDB.
        session_id = state.get('session_id')
        history_context = get_recent_messages(session_id=session_id, limit=10)  # Ten messages can cover up to five exchanges.
        formatted_history = []
        for history in history_context:
            role = history.get('role', '')
            text = history.get('text', '')
            formatted_context = f"角色:{role},内容:{text}"
            formatted_history.append(formatted_context)
        formatted_history_str = "/n".join(formatted_history)

        # Ask the model to identify products and rewrite the question.
        LLM_result: Dict[str, Any] = self.extractor.extract_item_name(original_query, formatted_history_str)

        item_names = LLM_result.get('item_names')
        rewritten_query = LLM_result.get('rewritten_query')

        # Match extracted names when available.
        if item_names:
            confirmed, options = self.aligner.search_and_align(item_names)
        else:
            confirmed, options = [], []

        # Set the next step based on match confidence.
        self._decide(confirmed, options, state, rewritten_query, item_names)

        # Keep the MongoDB conversation history in state.
        state['history'] = history_context
        return state

    def _decide(self, confirmed: List, options: List, state: QueryGraphState, rewritten_query: str, item_names: List):
        """

        Args:
            confirmed: Confirmed catalog names.
            options: Possible product matches.
            state: The query workflow state.
            rewritten_query: The rewritten question.
            item_names: Product names extracted by the language model.
        Returns:
        """
        if confirmed:
            state['item_names'] = confirmed
            state['rewritten_query'] = rewritten_query
        elif options:
            state["answer"] = (
                "Which product do you mean? "
                f"Possible matches: {', '.join(options)}."
            )
        else:
            state["answer"] = "Please provide a more specific product name or model number."


if __name__=='__main__':
    node = ConfirmItemNameNode()
    init_state = {
        'original_query': 'RS-12万用表和Matebook怎么用'
    }
    item_name = node.process(init_state)
    print(item_name)
