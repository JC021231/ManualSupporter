from typing import  List
from pymilvus.model.hybrid import BGEM3EmbeddingFunction


def generate_bge_m3_hybrid_vectors(model: BGEM3EmbeddingFunction, embedding_documents: List[str]):
    """
    Generate dense and sparse embeddings for a list of texts.
    Args:
        embedding_model: The BGE-M3 embedding model.
        embedding_documents: Texts to embed.
    Returns:
        {"dense": [...], "sparse": [...]}
    Raises:
        ValueError: The input is invalid.
        RuntimeError: Embedding generation failed.
    """
    # Validate input.
    if not embedding_documents:
        raise ValueError("embedding_documents must not be empty")

    if not all(isinstance(doc, str) and doc.strip() for doc in embedding_documents):
        raise ValueError("embedding_documents must contain only non-empty strings")


    # Generate embeddings.
    try:
        embedding_result = model.encode_documents(embedding_documents)
    except Exception as e:
        raise RuntimeError(f"BGE-M3 embedding generation failed: {e}") from e

    # Validate the embedding response.
    if 'dense' not in embedding_result or 'sparse' not in embedding_result:
        raise RuntimeError(f"Embedding response is missing required fields. Received: {list(embedding_result.keys())}")

    # Convert sparse CSR rows to dictionaries.
    try:
        processed_sparse = []
        csr_array = embedding_result['sparse']

        for index in range(len(embedding_documents)):
            start = csr_array.indptr[index]
            end = csr_array.indptr[index + 1]
            token_ids = csr_array.indices[start:end].tolist()
            weights = csr_array.data[start:end].tolist()
            processed_sparse.append(dict(zip(token_ids, weights)))
    except (IndexError, AttributeError) as e:
        raise RuntimeError(f"Could not read sparse vectors from the CSR matrix: {e}") from e

    # Return the dense and sparse embeddings.
    return {
        "dense": [den.tolist() for den in embedding_result["dense"]],
        "sparse": processed_sparse
    }
