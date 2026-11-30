import json
from typing import Optional, Tuple, List, Dict, Any

from langchain_core.messages import HumanMessage, SystemMessage
from pymilvus import MilvusClient, DataType

from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.config import ImportConfig
from knowledge.processor.import_processor.exceptions import StateFieldError, ValidationError, LLMError
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.prompt.import_prompt import ITEM_NAME_SYSTEM_PROMPT, ITEM_NAME_USER_PROMPT_TEMPLATE
from knowledge.utils.clients import storage_clients
from knowledge.utils.clients.ai_clients import AIClients
from knowledge.utils.clients.storage_clients import StorageClients


class RecordItemNameNode(BaseNode):
    name = 'record_item_name_node'

    def __init__(self, config: Optional[ImportConfig] = None):
        super().__init__(config)

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # Validate the state.
        file_title, trunks, item_name_trunk_k, item_name_trunk_size = self._validate(state)

        # Build the context for product identification.
        context_for_llm = self._prepare_context(trunks, item_name_trunk_k, item_name_trunk_size)

        # Ask the model to identify the product.
        llm_result = self._get_item_name(context_for_llm, file_title)

        # Embed the product name.
        dense_vector, sparse_vector = self._embedding_item_name(llm_result)

        # Store the product in Milvus.
        self._insert_to_milvus(dense_vector, sparse_vector, file_title, llm_result)

        # Update the state with the identified product.
        self._fill_back(state, trunks, llm_result)
        return state

    def _validate(self, state) -> Tuple[str, List, int, int]:

        # Fall back to the file title.
        file_title = state.get('file_title')
        # Read the document chunks for context.
        trunks = state.get('trunks')

        if not file_title:
            raise StateFieldError(node_name=self.name, field_name='file_title', expected_type=str)
        if not trunks or not isinstance(trunks, list):
            raise StateFieldError(node_name=self.name, field_name='trunks', expected_type=list)

        # Read the limits for chunk count and length.
        item_name_trunk_k = self.config.item_name_trunk_k
        item_name_trunk_size = self.config.item_name_trunk_size
        if not item_name_trunk_k or item_name_trunk_k <= 0:
            raise ValidationError(node_name=self.name, field_name='item_name_trunk_k', message = 'Invalid chunk count')
        if not item_name_trunk_size or item_name_trunk_size <= 0:
            raise ValidationError(node_name=self.name, field_name='item_name_trunk_size', message = 'Invalid chunk length')

        return file_title, trunks, item_name_trunk_k, item_name_trunk_size

    def _prepare_context(self, trunks: List[Dict], item_name_trunk_k: int, item_name_trunk_size: int) -> str:
        """
        Build the product-identification context for the language model.
        Args:
            trunks:
            item_name_trunk_k:
            item_name_trunk_size:
        Returns:
            The text to include in the prompt.
        """
        final_content = []
        for index, trunk in enumerate(trunks[:item_name_trunk_k]):
            if not isinstance(trunk, dict):
                continue
            content = f'[切片]-{index}' + trunk.get('body')
            final_content.append(content)

        return '\n'.join(final_content)

    def _get_item_name(self, context_for_llm: str, file_title: str) -> str:
        # Get the language model client.
        try:
            llm_client = AIClients.get_llm_client()
        except ConnectionError as e:
            self.logger.error(f'Could not initialize DeepSeek for product identification: {e}')
            return file_title

        # Load the system and user prompt templates.
        system_prompt = ITEM_NAME_SYSTEM_PROMPT
        human_prompt_template = ITEM_NAME_USER_PROMPT_TEMPLATE
        human_prompt = human_prompt_template.format(file_title=file_title, context=context_for_llm)

        # invoke
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        try:
            res = llm_client.invoke(input=messages)
            llm_result = res.content.strip()
            if llm_result == 'UNKNOWN':
                self.logger.info(f'Product identification returned no name. Using file title {file_title}')
                return file_title
            self.logger.info(f'Identified {llm_result} as the product in {file_title}')
            return llm_result
        except Exception as e:
            self.logger.error(f'Product identification failed: {e}')
            self.logger.info(f'Using file title {file_title} as the product name')
            return file_title

    def _embedding_item_name(self, llm_result: str) -> tuple[None, None] | tuple[List, Dict[str, Any]]:
        """

        Args:
            llm_result:

        Returns:
            The dense and sparse vectors.
        """
        # Get the embedding client.
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f'BGE-M3 connection failed: {e}')
            return None, None

        try:
            # Generate dense and sparse vectors.
            vector_result = bge_m3_client.encode_documents([llm_result])

            # Read the dense vector.
            dense_vector = vector_result.get('dense')[0].tolist()
            # Read the sparse vector.
            sparse_compressed = vector_result.get('sparse')
            start_index = sparse_compressed.indptr[0]
            end_index = sparse_compressed.indptr[1]
            token_ids = sparse_compressed.indices[start_index:end_index].tolist()
            datas = sparse_compressed.data[start_index:end_index].tolist()
            self.logger.info(f'Dense vector dimension: {len(dense_vector)}')
            self.logger.info(f'Sparse vector entries: {len(token_ids)}')
            # Convert the sparse vector to a dictionary.
            sparse_vector = dict(zip(token_ids, datas))
            return dense_vector, sparse_vector

        except Exception as e:
            self.logger.error(f'BGE-M3 could not embed {llm_result}: {e}')
            return None, None

    def _insert_to_milvus(self, dense_vector: List, sparse_vector: Dict, file_title: str, llm_result: str) -> None:
        """
        Store the identified product name and its dense and sparse vectors.
        The stored record has this shape {
            'dense':
            'sparse':
            'file_title':
            'item_name':
        }
        Args:
            dense_vector:
            sparse_vector:
            file_title:
            llm_result:

        Returns:

        """
        # Ensure both vectors are available.
        if not dense_vector or not sparse_vector:
            self.logger.error('No product vectors available to store')
            return
        try:
            # Get the Milvus client.
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f'Could not initialize the Milvus client: {e}')
            return

        # Milvus collection setup:
        # A collection is analogous to a table.
        # The schema defines field types.
        # An index makes a field searchable.
        try:
            # Create the Milvus collection if needed.
            item_name_collection = self.config.item_name_collection
            if not milvus_client.has_collection(item_name_collection):
                self._create_milvus_collection(milvus_client, item_name_collection)
        except ConnectionError as e:
            self.logger.error(f'Could not create the Milvus collection: {e}')
            return

        # Build the product record.
        item_name_data_row = {
            'file_title': file_title,
            'item_name': llm_result,
            'dense_vector': dense_vector,
            'sparse_vector': sparse_vector
        }

        # Insert the record.
        insert_result = milvus_client.insert(collection_name=item_name_collection, data = item_name_data_row)
        self.logger.info(f'Insert result: {insert_result}, primary keys: {insert_result.get("ids")}')


    def _create_milvus_collection(self, milvus_client: MilvusClient, item_name_collection: str):
        """
        Create the collection for product names.
        Args:
            milvus_client:
            item_name_collection:

        Returns:

        """
        schema = milvus_client.create_schema()
        schema.add_field(field_name='primary_key', datatype=DataType.VARCHAR, max_length=100, is_primary=True, auto_id=True)
        schema.add_field(field_name='file_title', datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name='item_name', datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name='dense_vector',
            index_name='dense_vector_index',
            index_type='AUTOINDEX',
            metric_type='COSINE'
        )
        index_params.add_index(
            field_name='sparse_vector',
            index_name='sparse_vector_index',
            index_type='SPARSE_INVERTED_INDEX',
            metric_type='IP'   # Sparse vectors support IP and BM25.
        )

        milvus_client.create_collection(collection_name=item_name_collection,
                                        schema=schema,
                                        index_params=index_params)

    def _fill_back(self, state, trunks: List[Dict], llm_result):
        """
        Attach the product name to the workflow state and its chunks.
        Args:
            state:
            llm_result: The product name identified by the model.
        Returns:
        """
        # Update the chunks referenced by the workflow state.
        for trunk in trunks:
            trunk['item_name'] = llm_result


        # Update the product name in state.
        state['item_name'] = llm_result


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("chunks_file", help="JSON file containing document chunks")
    parser.add_argument("output_file", help="Path for the updated chunk JSON")
    args = parser.parse_args()
    setup_logging()
    chunk_json_path = args.chunks_file
    with open(chunk_json_path, 'r', encoding='utf-8') as f:
        chunk_content = json.load(f)

    state = {
        'file_title': '万用表的使用',
        'trunks': chunk_content
    }

    node = RecordItemNameNode()
    result = node.process(state)

    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(state.get('trunks'), f, ensure_ascii=False, indent=2)
