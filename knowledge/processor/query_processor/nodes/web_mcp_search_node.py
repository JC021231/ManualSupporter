import asyncio
import json
from json import JSONDecodeError
from typing import Tuple, List, Dict, Any

from agents.mcp import MCPServerStreamableHttp

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.exceptions import StateFieldError
from knowledge.processor.query_processor.state import QueryGraphState


class WebMCPSearchNode(BaseNode):
    name = 'web_mcp_search_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # Validate search inputs.
        rewritten_query, item_names = self._validate_state(state)

        # Invoke the MCP search tool.
        # Run the async search from this synchronous workflow node.
        web_search_results = asyncio.run(self._execute_mcp_server(rewritten_query))

        # Handle empty results.
        if not web_search_results:
            return {}

        # Store the results in state.
        return {"web_search_docs": web_search_results}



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

    async def _execute_mcp_server(self, rewritten_query: str) -> List[Dict]:
        """
        Call the provider's web search tool over MCP.
        A server can expose several tools. Select the search tool by name.
        Args:
            rewritten_query:

        Returns:
        """
        async with MCPServerStreamableHttp(
            name="Web search",  # Client label for the MCP server.
            params={  # MCP endpoint and authorization settings.
                "url": self.config.mcp_dashscope_base_url,
                "headers": {"Authorization": f"Bearer {self.config.openai_api_key}"},
                "timeout": 60,  # Timeout in seconds.
            },
            cache_tools_list=True,  # Cache the list of available tools.
            max_retry_attempts=3,  # Retry limit.
        ) as mcp_client:

            # Call the search tool.
            web_search_result = await mcp_client.call_tool(tool_name="bailian_web_search",  # Provider-defined MCP tool name.
                                                           arguments={"query": rewritten_query, "count": 3})

            # Parse the response.
            # Locate the first text block.
            text_content = web_search_result.content[0]
            if not text_content:
                return []

            # Read the text block.
            text_content_text = text_content.text
            if not text_content_text:
                return []

            # Decode its JSON payload.
            try:
                text_content_obj: Dict[str, Any] = json.loads(text_content_text)

                # Read the web results.
                pages = text_content_obj.get('pages', [])
                if not pages:
                    return []

                # Map each result to the workflow format.
                web_search_results = []
                for page in pages:
                    web_search_results.append({
                        "snippet": page.get('snippet', '').strip(),
                        "title": page.get('title', '').strip(),
                        "url": page.get('url', '').strip(),
                    })
                return web_search_results
            except JSONDecodeError as e:
                self.logger.error(f"Web search response could not be parsed at offset {e.pos}: {e.msg}. Response: {e.doc}")
                return []
