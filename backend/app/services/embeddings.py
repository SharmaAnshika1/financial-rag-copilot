import numpy as np
from fastembed import TextEmbedding
from tokenizers import Tokenizer

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
EMBEDDING_MAX_TOKENS = 512


class LocalEmbedder:
    """
    Lightweight local ONNX embedding model (BAAI/bge-small-en-v1.5, 384 dims).
    Shared safely via @st.cache_resource (read-only weights, zero user data).
    Also exposes an un-truncated clone of the model's exact tokenizer so chunking
    stays strictly under the 512-token limit.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self.dim = EMBEDDING_DIM
        self.max_tokens = EMBEDDING_MAX_TOKENS
        self._model = TextEmbedding(model_name=model_name)
        # Clone BGE's exact tokenizer without truncation/padding for accurate chunking
        base_tok = self._model.model.tokenizer
        self.chunk_tokenizer: Tokenizer = Tokenizer.from_str(base_tok.to_str())
        self.chunk_tokenizer.no_truncation()
        self.chunk_tokenizer.no_padding()

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.chunk_tokenizer.encode(text, add_special_tokens=False).ids)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = list(self._model.embed(texts, batch_size=batch_size))
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        vec = next(self._model.embed([prefixed]))
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr
