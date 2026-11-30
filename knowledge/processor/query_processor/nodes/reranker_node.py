import math
from typing import List, Dict, Any

from knowledge.processor.query_processor.base import BaseNode
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.utils.clients.ai_clients import AIClients


class RerankerNode(BaseNode):
    name = "reranker_node"

    @staticmethod
    def _sigmoid(score: float) -> float:
        """Normalize a score to (0, 1) with the sigmoid function."""
        return 1.0 / (1.0 + math.exp(-score))

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """

        Args:
            state:

        Returns:
        """
        # Read the rewritten question.
        user_query = state.get('rewritten_query') or state.get('original_query')

        # Collect local and web results.
        rerank_inputs: List[Dict[str, Any]] = self._collect_rerank_inputs(state)

        # Rerank the combined results.
        refine_docs: List[Dict[str, Any]] = self._refine_rank(user_query, rerank_inputs)

        # Choose the number of results dynamically.
        # The score gap can help decide where to cut the ranked list.
        # A large fixed limit can add irrelevant context to the prompt.
        # A small fixed limit can remove relevant context.
        # Start with the configured bounds.
        # Tune these bounds with representative queries.
        # Apply the cutoff only after reranking.
        # min_top_k sets the minimum number of results to keep.
        # max_top_k sets the maximum number of results to keep.
        # A score gap indicates a cutoff, without measuring absolute relevance.
        reranked_docs = self._cliff_cutoff(refine_docs, self.config.rerank_min_top_k, self.config.rerank_max_top_k)

        state['reranked_docs'] = reranked_docs
        return state



    def _collect_rerank_inputs(self, state):
        """
        Collect local and web retrieval results for reranking.
        Args:
            state:

        Returns:
        """
        final_docs = []
        # Collect local search results.
        rrf_chunks = state.get('rrf_chunks') or []
        for chunk in rrf_chunks:
            # Validate the chunk record.
            if not chunk or not isinstance(chunk, dict):
                continue

            # Read the chunk fields.
            # Read the body.
            content = chunk.get('body', '')
            if not content:
                continue
            # Read the title.
            title = chunk.get('title', '')

            # Read the chunk ID.
            chunk_id = chunk.get('trunk_id')

            # Convert the chunk to the common document format.
            formated_local_doc = self._format_doc(content=content, chunk_id=chunk_id, title=title, source="local")

            final_docs.append(formated_local_doc)

        # Collect web search results.
        web_search_docs = state.get('web_search_docs') or []
        for doc in web_search_docs:

            # Validate the web result.
            if not doc or not isinstance(doc, dict):
                continue

            # Read the snippet.
            content = doc.get('snippet', '')
            # Read the title.
            title = doc.get('title', '')
            # Read the URL.
            url = doc.get('url', '')

            # Convert the web result to the common document format.
            formated_web_doc = self._format_doc(content=content, title=title, url=url, source="web")
            final_docs.append(formated_web_doc)

        self.logger.info(f"Collected {len(final_docs)} results for reranking")
        return final_docs

    def _format_doc(self, content: str, chunk_id: int = None, title: str = "", url: str = "", source: str = ""):
        """
        Convert local and web search hits to the same document format.
        Args:
            content:
            chunk_id:
            title:
            source:
            url:

        Returns:

        """
        return {
            "content": content,
            "chunk_id": chunk_id,
            "title": title,
            "url": url,
            "source": source
        }

    def _refine_rank(self, user_query: str, rerank_inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Score and rank the retrieved documents.
        Args:
            user_query: The question to score against.
            rerank_outputs: Combined local and web results.

        Returns:
            Dict[str,Any]:{"score","","other":"..."}

        """
        # Get the reranking model.
        try:
            rerank_client = AIClients.get_bge_reranker_client()
        except ConnectionError as e:
            self.logger.error(f"Could not initialize the BGE reranker: {str(e)}")
            return [{**d, "score": None} for d in rerank_inputs]

        # Pair the query with each document.
        query_doc_pairs = [(user_query, d.get('content')) for d in rerank_inputs]

        try:
            # Score each pair. Raw model scores can be any real number.
            rerank_scores = rerank_client.compute_score(sentence_pairs=query_doc_pairs)

            # Attach scores to the documents.
            doc_score = [{**d, "score": self._sigmoid(float(s))} for d, s in zip(rerank_inputs, rerank_scores)]

            # Sort by descending score.
            sorted_doc_score = sorted(doc_score, key=lambda x: x['score'], reverse=True)

            # Return the ranked documents.
            return sorted_doc_score
        except Exception as e:
            self.logger.error(f"The BGE reranker could not score the results: {str(e)}")
            return [{**d, "score": None} for d in rerank_inputs]

    def _cliff_cutoff(self, refine_docs: List[Dict[str, Any]], rerank_min_top_k: int, rerank_max_top_k: int) -> List[Dict[str, Any]]:
        """
          Choose a result cutoff based on gaps between normalized scores.
          Find the largest gap and keep at least min_top_k results when available.
        """
        upper_bound = min(rerank_max_top_k, len(refine_docs))
        lower_bound = min(rerank_min_top_k, upper_bound)
        cutoff = upper_bound
        max_gap = 0

        # Scan the adjacent score gaps from the top of the list.
        for i in range(0, upper_bound - 1):
            current_score = refine_docs[i].get('score')
            next_score = refine_docs[i + 1].get('score')

            if current_score is None or next_score is None:
                continue

            gap = current_score - next_score

            if gap >= 0.15 and gap > max_gap:
                max_gap = gap
                cutoff = i + 1
                self.logger.info(f"Score gap found at position {i + 1}")

        # Keep at least lower_bound results when available.
        cutoff = max(cutoff, lower_bound)

        cutoff_docs = refine_docs[:cutoff]

        return cutoff_docs


if __name__ == "__main__":
    print("=" * 60)
    print("Testing the reranking node")
    print("=" * 60)

    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {"chunk_id": "local_1", "title": "主板维修手册",
             "body": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
            {"chunk_id": "local_2", "title": "闲聊",
             "body": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
        ],
        "web_search_docs": [
            {"url": "https://example.com/repair", "title": "短路查修指南",
             "snippet": "主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。"},
            {"url": "https://example.com/news", "title": "科技新闻",
             "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
        ],
    }

    print("Input state:")
    print(f"  Query: {mock_state['rewritten_query']}")
    print(f"  Local documents: {len(mock_state['rrf_chunks'])}")
    print(f"  Web documents: {len(mock_state['web_search_docs'])}")
    print("-" * 60)

    node = RerankerNode()
    result = node.process(mock_state)
