from sentence_transformers import SentenceTransformer


class LocalEmbedder:
    """Wrapper around SentenceTransformers for deterministic local dense embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim: int = self.model.get_embedding_dimension()

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encodes document chunks into L2-normalized dense vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encodes a single search query into an L2-normalized dense vector."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")
        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()