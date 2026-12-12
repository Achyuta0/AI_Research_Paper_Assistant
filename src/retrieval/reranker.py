from typing import Any
from sentence_transformers import CrossEncoder


def format_citation(item: dict[str, Any]) -> str:
    """Formats a human-readable citation tag from chunk metadata."""
    source = item.get("source", "unknown")
    page = item.get("page", "?")
    return f"[{source}, Page {page}]"


class CrossEncoderReranker:
    """Second-stage precision reranker using a local Cross-Encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Scores (query, chunk_text) pairs jointly and returns top-k results with citations."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not candidates:
            return []

        pairs = [(query, item["text"]) for item in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        reranked: list[dict[str, Any]] = []
        for item, score in zip(candidates, scores):
            enriched = dict(item)
            enriched["rerank_score"] = float(score)
            enriched["citation"] = format_citation(enriched)
            reranked.append(enriched)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
