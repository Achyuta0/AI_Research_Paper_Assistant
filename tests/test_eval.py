import pytest
from src.evaluation.eval_rag import evaluate_retriever, recall_at_k, reciprocal_rank


def test_recall_and_rr_hit_at_rank_2():
    retrieved = [
        {"source": "paper.pdf", "page": 5},
        {"source": "paper.pdf", "page": 1},
        {"source": "paper.pdf", "page": 3},
    ]
    assert recall_at_k(retrieved, "paper.pdf", 1, k=3) == 1.0
    assert reciprocal_rank(retrieved, "paper.pdf", 1, k=3) == 0.5


def test_recall_and_rr_miss():
    retrieved = [
        {"source": "paper.pdf", "page": 2},
        {"source": "other.pdf", "page": 1},
    ]
    assert recall_at_k(retrieved, "paper.pdf", 1, k=3) == 0.0
    assert reciprocal_rank(retrieved, "paper.pdf", 1, k=3) == 0.0


def test_evaluate_retriever_aggregates_metrics():
    dataset = [
        {"question": "q1", "expected_source": "p.pdf", "expected_page": 1},
        {"question": "q2", "expected_source": "p.pdf", "expected_page": 2},
    ]

    def fake_search(query: str, k: int) -> list[dict]:
        if query == "q1":
            return [{"source": "p.pdf", "page": 1}]
        return [{"source": "p.pdf", "page": 9}, {"source": "p.pdf", "page": 2}]

    metrics = evaluate_retriever(dataset, fake_search, k=3)
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr"] == 0.75
    assert metrics["avg_latency_ms"] >= 0.0


def test_evaluate_retriever_empty_dataset_raises():
    with pytest.raises(ValueError):
        evaluate_retriever([], lambda q, k: [], k=3)