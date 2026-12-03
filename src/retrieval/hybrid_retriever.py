from typing import Any
from src.embedding.embedder import LocalEmbedder
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_store import QdrantVectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Merges multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    fused_scores: dict[str, float] = {}
    chunk_records: dict[str, dict[str, Any]] = {}

    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in chunk_records:
                chunk_records[cid] = dict(item)

    sorted_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: fused_scores[cid],
        reverse=True,
    )[:top_k]

    fused_results: list[dict[str, Any]] = []
    for cid in sorted_ids:
        record = chunk_records[cid]
        record["rrf_score"] = fused_scores[cid]
        fused_results.append(record)
    return fused_results


class HybridRetriever:
    """Combines dense Qdrant vector search and sparse BM25 keyword search via RRF."""

    def __init__(
        self,
        embedder: LocalEmbedder,
        vector_store: QdrantVectorStore,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
        source: str | None = None,
        page: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieves dense + sparse candidates with optional metadata filters and fuses via RRF."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be greater than 0")

        # 1. Dense semantic search (filtered inside Qdrant)
        query_vector = self.embedder.embed_query(query)
        dense_hits = self.vector_store.similarity_search(
            query_vector=query_vector,
            top_k=candidate_k,
            source=source,
            page=page,
        )

        # 2. Sparse BM25 keyword search (fetch wider pool if metadata filters are active)
        raw_sparse_limit = max(candidate_k * 3, 25) if (source is not None or page is not None) else candidate_k
        sparse_hits = self.bm25_retriever.search(query=query, top_k=raw_sparse_limit)

        if source is not None:
            sparse_hits = [hit for hit in sparse_hits if hit["source"] == source]
        if page is not None:
            sparse_hits = [hit for hit in sparse_hits if hit["page"] == page]
        sparse_hits = sparse_hits[:candidate_k]

        # 3. Fuse rankings with Reciprocal Rank Fusion
        return reciprocal_rank_fusion(
            ranked_lists=[dense_hits, sparse_hits],
            rrf_k=self.rrf_k,
            top_k=top_k,
        )