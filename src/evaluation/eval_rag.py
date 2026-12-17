import json
import time
from pathlib import Path
from typing import Callable


def recall_at_k(retrieved: list[dict], expected_source: str, expected_page: int, k: int = 3) -> float:
    """Returns 1.0 if the expected (source, page) appears in top-k results, else 0.0."""
    for item in retrieved[:k]:
        if item.get("source") == expected_source and item.get("page") == expected_page:
            return 1.0
    return 0.0


def reciprocal_rank(retrieved: list[dict], expected_source: str, expected_page: int, k: int = 3) -> float:
    """Returns 1/rank of the first matching (source, page) in top-k results, else 0.0."""
    for rank, item in enumerate(retrieved[:k], start=1):
        if item.get("source") == expected_source and item.get("page") == expected_page:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    dataset: list[dict],
    search_fn: Callable[[str, int], list[dict]],
    k: int = 3,
) -> dict[str, float]:
    """Runs search_fn on every question and returns mean Recall@k, MRR, and latency_ms."""
    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    recalls: list[float] = []
    rrs: list[float] = []
    latencies: list[float] = []

    for row in dataset:
        start = time.perf_counter()
        results = search_fn(row["question"], k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        recalls.append(recall_at_k(results, row["expected_source"], row["expected_page"], k))
        rrs.append(reciprocal_rank(results, row["expected_source"], row["expected_page"], k))
        latencies.append(elapsed_ms)

    n = len(dataset)
    return {
        f"recall@{k}": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
    }


def load_dataset(path: str | Path = "data/eval_dataset.json") -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    from src.ingestion.pdf_loader import load_pdf
    from src.chunking.chunking import chunk_pages
    from src.embedding.embedder import LocalEmbedder
    from src.retrieval.vector_store import QdrantVectorStore
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import CrossEncoderReranker

    pdf_path = Path("data/uploads/A_cross_platform_AIPCP.pdf")
    if not pdf_path.exists():
        raise FileNotFoundError(f"Put your PDF at {pdf_path} before running eval.")

    dataset = load_dataset("data/eval_dataset.json")

    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)

    embedder = LocalEmbedder()
    vector_store = QdrantVectorStore(storage_path=":memory:")
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)

    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(vector_store=vector_store, bm25_retriever=bm25, embedder=embedder)
    reranker = CrossEncoderReranker()

    modes = {
        "Dense Only": lambda q, k: vector_store.similarity_search(embedder.embed_query(q), top_k=k),
        "Hybrid (RRF)": lambda q, k: hybrid.search(q, top_k=k),
        "Hybrid + Reranker": lambda q, k: reranker.rerank(q, hybrid.search(q, top_k=10), top_k=k),
    }

    print(f"\nEvaluation on {len(dataset)} questions (k=3)\n" + "-" * 52)
    print(f"{'Mode':<20} | {'Recall@3':>8} | {'MRR':>6} | {'Avg ms':>8}")
    print("-" * 52)
    for name, fn in modes.items():
        metrics = evaluate_retriever(dataset, fn, k=3)
        print(f"{name:<20} | {metrics['recall@3']:>8.4f} | {metrics['mrr']:>6.4f} | {metrics['avg_latency_ms']:>8.2f}")