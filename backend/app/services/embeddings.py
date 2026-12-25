import numpy as np
from fastembed import TextEmbedding

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


class LocalEmbedder:
    """
    Lightweight local ONNX embedding model (BAAI/bge-small-en-v1.5, 384 dims).
    Shared safely via @st.cache_resource (read-only weights, zero user data).
    Produces L2-normalized vectors so cosine similarity is a fast dot product.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self.dim = EMBEDDING_DIM
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = list(self._model.embed(texts, batch_size=batch_size))
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def embed_query(self, query: str) -> np.ndarray:
        # BGE models benefit from the standard query prefix for asymmetric retrieval
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        vec = next(self._model.embed([prefixed]))
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr
