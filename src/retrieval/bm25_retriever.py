import re
from typing import Any
from rank_bm25 import BM25Okapi
from src.models.schemas import DocumentChunk


def tokenize(text: str) -> list[str]:
    """Lowercases text and extracts alphanumeric tokens (preserving hyphenated terms like td-mpc)."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class BM25Retriever:
    """In-memory sparse keyword retriever using BM25Okapi over DocumentChunks."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if chunks else None

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Returns top-k chunks ranked by BM25 lexical relevance score."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not self.chunks or self.bm25 is None:
            return []

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return []

        query_terms = set(tokenized_query)
        scores = self.bm25.get_scores(tokenized_query)

        # Keep chunks that share at least one lexical token with the query,
        # even on tiny 1-2 chunk corpora where BM25Okapi IDF can be 0.0.
        matching_indices = [
            idx
            for idx, doc_tokens in enumerate(self.tokenized_corpus)
            if query_terms.intersection(doc_tokens)
        ]
        ranked_indices = sorted(
            matching_indices,
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "score": float(scores[idx]),
                    "source": chunk.source,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                }
            )
        return results

    def add_chunks(self, new_chunks: list[DocumentChunk]) -> None:
        """Adds or updates chunks by chunk_id and rebuilds the BM25 index."""
        by_id = {c.chunk_id: c for c in self.chunks}
        for chunk in new_chunks:
            by_id[chunk.chunk_id] = chunk
        self.chunks = list(by_id.values())
        self.tokenized_corpus = [tokenize(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.chunks else None