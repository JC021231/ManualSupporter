import json
import os
from typing import Optional, List, Dict, Any

from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from torch._C import AnyType

from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.config import ImportConfig
from knowledge.processor.import_processor.exceptions import StateFieldError, EmbeddingError
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.utils.clients.ai_clients import AIClients


class EmbeddingTrunksNode(BaseNode):
    name = 'embedding_trunks_node'
    def __init__(self, config: Optional[ImportConfig] = None):
        super().__init__(config)

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # Validate the chunk structure.
        trunks = self._validate(state)

        # Get the embedding model.
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f'BGE-M3 connection failed: {e}')
            raise EmbeddingError(node_name=self.name, message=f'Could not initialize BGE-M3:{e}')

        # Read the batch size and total chunk count.
        batch_size = self.config.embedding_batch_size
        trunks_number = len(trunks)

        # Process the chunks in batches.
        total_batches_with_vector = []
        for index in range(0, trunks_number, batch_size):
            # Select the current batch.
            batch = trunks[index:index+batch_size]
            # Calculate the last position for the progress log.
            batch_end = index + len(batch)
            self.logger.info(f'Embedding chunks{index+1} - {batch_end} / {trunks_number}')
            # Write dense and sparse vectors to the chunks in state.
            current_trunks = self._embed_batch(bge_m3_client, batch)
            total_batches_with_vector.extend(current_trunks)

        # Store the updated chunks.
        state['trunks'] = total_batches_with_vector

        # Save the chunks as JSON.
        file_dir = state.get('file_dir')
        with open(os.path.join(file_dir, 'with_embedding_trunks.json'), 'w', encoding='utf-8') as f:
            json.dump(state.get('trunks'), f, ensure_ascii=False, indent=2)


        return state



    def _validate(self, state) -> List[Dict[str, Any]]:
        """
        Validate the workflow state.
        Args:
            state:
        Returns:
        """
        trunks = state.get('trunks')

        # Check the chunk list and its entries.
        if not trunks or not isinstance(trunks, List):
            self.logger.error('The chunk list is empty or malformed')
            raise StateFieldError(node_name=self.name, field_name='trunks', expected_type=List)

        for trunk in trunks:
            if not isinstance(trunk, Dict):
                raise StateFieldError(node_name=self.name, field_name='trunks', expected_type=Dict)

        return trunks

    def _embed_batch(self, bge_m3_client: BGEM3EmbeddingFunction, batch: List[Dict]):
        """
        Generate embeddings for a batch of chunks.
        Args:
            bge_m3_client:
            batch: The current batch of chunks.
        Returns:

        """
        # Collect the text to embed.
        embedding_content = []
        for trunk in batch:
            embedding_content.append(f"{trunk.get('item_name')} \n {trunk.get('body')}")

        # Generate the embedding vectors.
        try:
            vectors = bge_m3_client.encode_documents(embedding_content)
        except Exception as e:
            raise EmbeddingError(node_name=self.name, message=f'Embedding failed: {e}')
        if not vectors:
            raise EmbeddingError(node_name=self.name, message='Embedding returned an empty vector')


        # Read the vectors from the response.
        for index, trunk in enumerate(batch):
            # Read the dense vector.
            trunk['dense_vector'] = vectors.get('dense')[index].tolist()

            # Read the sparse vector.
            sparse_compressed = vectors.get('sparse')
            start_index = sparse_compressed.indptr[index]
            end_index = sparse_compressed.indptr[index+1]
            token_ids = sparse_compressed.indices[start_index:end_index].tolist()
            datas = sparse_compressed.data[start_index:end_index].tolist()
            # Convert the sparse vector to a dictionary.
            sparse_vector = dict(zip(token_ids, datas))
            # Attach the vectors to the chunk.
            trunk['sparse_vector'] = sparse_vector

        # The batch holds references to the chunks updated in state.
        return batch

if __name__=="__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("chunks_file", help="JSON file containing document chunks")
    args = parser.parse_args()
    setup_logging()
    with open(args.chunks_file, 'r', encoding='utf-8') as f:
        trunks = json.load(f)
    node = EmbeddingTrunksNode()
    result = node.process({'trunks': trunks})
