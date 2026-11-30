import os

from dotenv import load_dotenv
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

load_dotenv()

client = BGEM3EmbeddingFunction(
    model_name=os.environ["BGE_M3_MODEL"],
    device = "cuda:0",
    use_cuda = False,        # Disable half precision on CPU.
)

print(client)

vector_result = client.encode_queries(['你是谁'])
# Read the dense vector (1024 dimensions by default).
# print(vector_result.get('dense')[0].tolist())

# Read token IDs and weights from the sparse vector.
print(vector_result.get('sparse'))
sparse_compressed = vector_result.get('sparse')
start_index = sparse_compressed.indptr[0]
end_index = sparse_compressed.indptr[1]
token_ids = sparse_compressed.indices[start_index:end_index].tolist()
datas = sparse_compressed.data[start_index:end_index].tolist()
# Convert the sparse vector to a dictionary.
sparse_vector = dict(zip(token_ids, datas))
print(sparse_vector)
