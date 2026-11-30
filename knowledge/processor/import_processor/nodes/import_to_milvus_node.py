import json
import os
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, Sequence

from pymilvus import MilvusClient, DataType
from pymilvus.milvus_client import milvus_client

from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.config import ImportConfig
from knowledge.processor.import_processor.exceptions import StateFieldError, ValidationError, MilvusError
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.utils.clients.ai_clients import AIClients
from knowledge.utils.clients.storage_clients import StorageClients

@dataclass
class _SCALAR_FIELD_SPC:
    field_name: str
    field_type: DataType
    max_length: Optional[int] = None

_SCALAR_FIELDS: Sequence[_SCALAR_FIELD_SPC] = [
    _SCALAR_FIELD_SPC(field_name='body', field_type=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name='title', field_type=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name='parent_title', field_type=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name='file_title', field_type=DataType.VARCHAR, max_length=65535),
    _SCALAR_FIELD_SPC(field_name='item_name', field_type=DataType.VARCHAR, max_length=65535),
]



class _MilvusSchemaBuilder():
    """
    Build and populate Milvus collections for document chunks.
    """
    @staticmethod
    def build_schema(milvus_client: MilvusClient, dim):
        """
        Create the collection schema.
        Args:
            milvus_client:
            dim:
        Returns:
        """
        # Dynamic fields allow additional data alongside the required schema fields.
        schema = milvus_client.create_schema(enable_dynamic_field=True)

        # Add vector fields.
        schema.add_field(field_name='trunk_id', datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)

        # Add scalar fields.
        for spec in _SCALAR_FIELDS:
            kwargs: Dict = {
                'field_name': spec.field_name,
                'datatype': spec.field_type,
            }
            if spec.max_length:
                kwargs['max_length'] = spec.max_length
            schema.add_field(**kwargs)

        return schema

class _MilvusIndexBuilder():
    @staticmethod
    def build_index_params(milvus_client, collection_name):
        index_params = milvus_client.prepare_index_params(collection_name=collection_name)

        index_params.add_index(field_name='dense_vector', index_name='dense_vector_index',
                               index_type='AUTOINDEX', metric_type='COSINE')
        index_params.add_index(field_name='sparse_vector', index_name='sparse_vector_index',
                               index_type='SPARSE_INVERTED_INDEX', metric_type='IP')

        return index_params


class _MilvusInsertData():

    def __init__(self, milvus_client, collection_name):
        self.milvus_client = milvus_client
        self.collection_name = collection_name

    def insert_rows(self, datas: List[Dict]):
        # Insert the rows into Milvus.
        inserted_result = self.milvus_client.insert(collection_name=self.collection_name, data=datas)

        # The returned IDs follow the input order.
        trunk_ids = inserted_result.get('ids')

        # Attach the IDs to the original rows.
        for trunk_id, trunk in zip(trunk_ids, datas):
            trunk['trunk_id'] = trunk_id

        return datas







class ImportToMilvusNode(BaseNode):
    """
    Validate and persist document chunks in Milvus.
    """
    name = 'import_to_milvus_node'
    def __init__(self, config: Optional[ImportConfig] = None):
        super().__init__(config)

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # Validate the workflow state.
        validated_trunks, dim = self._validate_state(state)

        # Get the Milvus client.
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f'Could not initialize the Milvus client: {e}')
            raise MilvusError(message=f'Could not initialize the Milvus client: {e}', node_name=self.name)

        # Ensure the chunk collection exists.
        self._create_trunks_collection(milvus_client, self.config.chunks_collection, dim)

        # Insert the chunk data.
        inserter = _MilvusInsertData(milvus_client, self.config.chunks_collection)
        inserted_trunks = inserter.insert_rows(validated_trunks)

        return state







    def _validate_state(self, state) -> Tuple[List[Dict], int]:
        trunks = state.get('trunks')
        validated_trunks = []
        if not trunks or not isinstance(trunks, list):
            raise StateFieldError(node_name=self.name, field_name='trunks', expected_type=list)
        for index, trunk in enumerate(trunks):
            if not isinstance(trunk, dict):
                raise StateFieldError(node_name=self.name, field_name='trunks', expected_type=Dict)
            if trunk.get('dense_vector') and trunk.get('sparse_vector'):
                validated_trunks.append(trunk)
            else:
                self.logger.warning(f"Skipping chunk {index+1} because its vectors are missing")

        if not validated_trunks:
            raise ValidationError('No chunks have valid vectors to store')

        dim = len(validated_trunks[0]['dense_vector'])
        self.logger.info(f'Valid chunks: {len(validated_trunks)}, dense vector dimension: {dim}')
        return validated_trunks, dim



    def _create_trunks_collection(self, milvus_client: MilvusClient, trunks_collection_name: str, dim: int):
        # Check whether the collection already exists.
        if milvus_client.has_collection(trunks_collection_name):
            self.logger.info(f'Collection {trunks_collection_name} already exists')
            return

        # Build the schema.
        schema = _MilvusSchemaBuilder.build_schema(milvus_client, dim)

        # Build the index parameters.
        index_params = _MilvusIndexBuilder.build_index_params(milvus_client, trunks_collection_name)

        # Create the collection.
        milvus_client.create_collection(collection_name=trunks_collection_name, schema=schema, index_params=index_params)




if __name__=='__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("chunks_file", help="JSON file containing embedded document chunks")
    args = parser.parse_args()
    setup_logging()
    with open(args.chunks_file, 'r', encoding='utf-8') as f:
        trunks = json.load(f)

    node = ImportToMilvusNode()
    result = node.process({'trunks': trunks})
