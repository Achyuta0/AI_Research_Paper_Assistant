from pathlib import Path
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from src.models.schemas import DocumentChunk


class QdrantVectorStore:
    """Manages local or remote Qdrant collections, idempotent upserts, and filtered similarity search."""

    def __init__(
        self,
        collection_name: str = "research_papers",
        vector_size: int = 384,
        storage_path: str | Path | None = "./qdrant_data",
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size

        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
        elif storage_path == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=str(storage_path))

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Creates the Qdrant collection if it does not already exist."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Upserts chunks and their vectors into Qdrant idempotently."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and embeddings ({len(embeddings)})"
            )
        if not chunks:
            return 0

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "source": chunk.source,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, embeddings)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        return len(points)

    def _build_filter(
        self,
        source: str | None = None,
        page: int | None = None,
    ) -> Filter | None:
        """Builds a Qdrant metadata Filter when source or page constraints are provided."""
        conditions: list[FieldCondition] = []
        if source is not None:
            conditions.append(FieldCondition(key="source", match=MatchValue(value=source)))
        if page is not None:
            conditions.append(FieldCondition(key="page", match=MatchValue(value=page)))
        return Filter(must=conditions) if conditions else None

    def similarity_search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        source: str | None = None,
        page: int | None = None,
    ) -> list[dict[str, Any]]:
        """Returns top-k most similar chunks, optionally filtered by source filename and/or page."""
        query_filter = self._build_filter(source=source, page=page)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                {
                    "chunk_id": str(point.id),
                    "score": float(point.score),
                    "source": payload.get("source"),
                    "page": payload.get("page"),
                    "chunk_index": payload.get("chunk_index"),
                    "text": payload.get("text"),
                }
            )
        return results