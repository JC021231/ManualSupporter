from typing import List, Dict, Any, Tuple

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.prompt.query_prompt import ANSWER_PROMPT
from knowledge.utils.clients.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.task_util import set_task_result


class AnswerOutputNode(BaseNode):
    name = 'answer_output_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        Return an existing answer, or generate one from retrieved documents.
        Read the answer, if any, from the workflow state.
        A clarification answer can be returned directly in either response mode.
        Use the language model when retrieval is needed, with SSE or a complete HTTP response.
        Args:
            state:
        Returns:
        """

        # Read the streaming flag.
        is_stream = state.get('is_stream')
        # Read the task ID.
        task_id = state.get('task_id')

        is_FINAL = False

        # Check whether a prior node already set the answer.
        if state.get('answer'):
            # Publish the existing answer.
            self._push_exist_answer(state, task_id)
            is_FINAL = False
        else:
            # Generate an answer from the retrieved context.
            # Build the prompt.
            prompt = self._build_prompt(state)
            # Call the model in the requested response mode.
            self._generate_answer(prompt, task_id, state)
            is_FINAL = True  # The model stream already emitted its deltas. A final event is still needed.

        # Persist the question and answer.
        # Save both model answers and clarification answers.
        self.save_history(state)

        # Send the final event to close the stream.
        if is_stream:
            # Finalize a streamed model answer.
            if is_FINAL:
                push_sse_event(task_id=task_id, event=SSEEvent.FINAL, data={})
            # Send a precomputed answer with its final event.
            else:
                push_sse_event(task_id=task_id, event=SSEEvent.FINAL, data={"answer": state.get('answer')})

        # Return the updated state.
        return state


    def _push_exist_answer(self, state: QueryGraphState, task_id: str):
        """
        Args:
            self:
            task_id:
            is_stream:
            state:

        Returns:
        """

        # Store the complete answer for non-streaming requests.
        if not state.get('is_stream'):
            set_task_result(task_id=task_id, key='answer', value=state.get('answer'))



    def _build_prompt(self, state: QueryGraphState):
        max_context_chars = self.config.max_context_chars
        # Read the original question.
        user_query = state.get('rewritten_query')

        # Read the catalog product names.
        item_names = state.get('item_names') or []

        # Format the retrieved documents.
        retrieval_context = state.get('reranked_docs') or []
        formatted_context, remain_usage_chars = self._format_retrieval_context(retrieval_context, max_context_chars)

        # Format recent conversation history.
        chat_history_context = state.get('history') or []  # The first turn can have no history.
        formatted_history = self._format_chat_history(chat_history_context, remain_usage_chars)

        # Fill the prompt template.
        return ANSWER_PROMPT.format(
            context=formatted_context or "暂无检索到上下文",
            history=formatted_history or "暂无历史上下文",
            item_names=",".join(item_names),
            question=user_query
        )

    def _format_retrieval_context(self, retrieval_context: List[Dict[str, Any]], max_context_chars: int) -> Tuple[
        str, int]:
        """
        Prepare retrieved documents for the language model.
        Include source metadata alongside the document text.
        Args:
            retrieval_context: The retrieved documents.
            max_context_chars: Maximum length of the formatted context.
        Returns:
            The retrieved context formatted as text.
        """
        # Iterate over the retrieved documents.
        formatted_lines = []
        usage = 0
        for index, context in enumerate(retrieval_context, 1):

            # Read the document text.
            content = context.get('content', "")

            # Skip documents without text.
            if not content:
                continue

            # Start the metadata block.
            metadata_content = [f"[文档:{index}]"]

            # Set which additional metadata fields to include.
            for meta_field, template in [("chunk_id", "[chunk_id={}]"),
                                         ("title", "[title={}]"),
                                         ("source", "[source={}]"),
                                         ("url", "[url={}]")]:
                # Read the metadata value.
                filed_value = str(context.get(meta_field, "")).strip()

                # Format the metadata entry.
                if filed_value:
                    metadata_content.append(template.format(filed_value))

            # Read the relevance score.
            doc_score = context.get('score')

            # Append the score when present.
            if doc_score is not None:
                metadata_content.append(f"[score={float(doc_score):.6f}]")

            # Combine the metadata and document text.
            formatted_line = " ".join(metadata_content) + "\n" + content

            # Include the blank-line separators in the character count.
            sep_chars = 2 if formatted_lines else 0

            total_length = sep_chars + len(formatted_line)

            # Check the context length limit.
            if usage + total_length > max_context_chars:
                break
            else:
                formatted_lines.append(formatted_line)
                usage += total_length

        return "\n\n".join(formatted_lines), max_context_chars - usage

    def _generate_answer(self, prompt: str, task_id: str, state: QueryGraphState):
        """
        Generate an answer and update the workflow state.
        Args:
            prompt: The formatted answer prompt.
            task_id: The query task ID.
            state:
        Returns:
        """

        # Get the language model client.
        try:
            llm_client = AIClients.get_llm_client()
        except ConnectionError as e:
            self.logger.error(f"Could not initialize the language model client: {str(e)}")
            state['answer'] = "The language model cannot answer right now."
            return

        # Select the response mode.
        if state.get('is_stream'):
            # Stream the model response.
            # Read incremental output from the model.
            # Send each increment to the SSE queue.
            state['answer'] = self._stream_llm(task_id, prompt, llm_client)

        else:
            # Request the complete model response.
            state['answer'] = self._invoke_llm(prompt, llm_client)
            # Store the answer for the non-streaming request.
            set_task_result(task_id=task_id, key="answer", value=state['answer'])

    def _invoke_llm(self, prompt: str, llm_client) -> str:
        """
        Request a complete answer from the language model.
        Args:
            prompt:
            llm_client:

        Returns:

        """
        try:
            # Call the model synchronously.
            llm_res = llm_client.invoke(prompt)

            # Read the response text.
            llm_content = getattr(llm_res, 'content', "") or ""

            # Handle empty responses.
            if not llm_content:
                return "The language model cannot answer right now."

            return llm_content
        except Exception as e:
            return "The language model cannot answer right now."

    def _stream_llm(self, task_id, prompt, llm_client) -> str:
        """
        Stream a model answer through the task's SSE queue.
        Args:
            prompt:
            llm_client:

        Returns:

        """
        full_delta = ""  # Accumulate the complete answer.
        try:
            # Stream the model response.
            for chunk in llm_client.stream(prompt):

                # Read this increment.
                delta_text = getattr(chunk, 'content', "") or ""
                if delta_text:  # Forward the increment to the SSE queue.
                    push_sse_event(task_id=task_id,
                                   event=SSEEvent.DELTA,
                                   data={"delta": delta_text}
                                   )
                    full_delta += delta_text
        except Exception as e:
            return "The language model cannot answer right now."

        return full_delta

    def save_history(self, state: QueryGraphState):
        """
        Save the question and answer to conversation history.
        Messages are stored in the chat_message collection of the configured MongoDB database.
        Args:
            state:

        Returns:
        """
        # Read the session ID.
        session_id = state.get('session_id')

        # Read the original question.
        user_query = state.get('original_query')

        # Read the rewritten question.
        rewritten_query = state.get('rewritten_query')

        # Read the product names.
        item_names = state.get('item_names') or []


        try:
            # Save the user's message.
            save_chat_message(
                session_id=session_id,
                role="user",
                text=user_query,
                rewritten_query=rewritten_query,
                item_names=item_names
            )

            # Save the assistant's reply.
            save_chat_message(session_id=session_id,
                              role="assistant",
                              text=state.get('answer'),
                              rewritten_query=rewritten_query,
                              item_names=item_names
                              )
        except Exception as e:
            self.logger.error(f"Could not save conversation history in MongoDB: {str(e)}")

    def _format_chat_history(self, chat_history_context: List[Dict[str, Any]], usage_chars: int) -> str:
        """
        Format recent conversation history for the model.
        Args:
            chat_history_context: The conversation messages.
            usage_chars: Maximum number of characters available.
        Returns:
        """

        formatted_lines = []
        used_chars = 0
        # Iterate over the history messages.
        role_map = {"user": "用户", "assistant": "助手"}
        for msg in chat_history_context:
            # Read the message role.
            role = msg.get('role', '')

            # Read the message text.
            text = msg.get('text', '')

            # Format the message line.
            if not text or role not in role_map:
                continue

            formatted_line = f"{role_map[role]}: {text}"

            # Count separator characters.
            seperator_usage = 1 if formatted_lines else 0

            # Check the history length limit.
            total_usage = seperator_usage + len(formatted_line)

            if used_chars + total_usage > usage_chars:
                break

            formatted_lines.append(formatted_line)
            used_chars += total_usage

        return "\n".join(formatted_lines)
