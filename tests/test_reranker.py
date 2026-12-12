import pytest
from src.chunking.chunking import chunk_pages
from src.embedding.embedder import LocalEmbedder
from src.ingestion.pdf_loader import load_pdf
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker, format_citation
from src.retrieval.vector_store import QdrantVectorStore


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")


class TestCrossEncoderReranker:
    def test_format_citation(self):
        assert format_citation({"source": "129466.pdf", "page": 4}) == "[129466.pdf, Page 4]"

    def test_reranker_promotes_most_relevant_passage(self, reranker: CrossEncoderReranker):
        candidates = [
            {
                "chunk_id": "c1",
                "source": "uav.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "The cafeteria menu offers coffee and sandwiches during conference breaks.",
            },
            {
                "chunk_id": "c2",
                "source": "uav.pdf",
                "page": 3,
                "chunk_index": 1,
                "text": "TD-MPC uses a learned latent dynamics model to optimize control actions under wind gusts.",
            },
        ]
        results = reranker.rerank("How does TD-MPC handle wind gusts?", candidates, top_k=2)

        assert len(results) == 2
        assert results[0]["chunk_id"] == "c2"
        assert results[0]["citation"] == "[uav.pdf, Page 3]"
        assert results[0]["rerank_score"] > results[1]["rerank_score"]

    def test_empty_candidates_returns_empty_list(self, reranker: CrossEncoderReranker):
        assert reranker.rerank("any valid query", []) == []

    def test_end_to_end_hybrid_plus_rerank_on_sample_pdf(self, reranker: CrossEncoderReranker):
        pages = load_pdf("src/ingestion/docs/129466.pdf")
        chunks = chunk_pages(pages, chunk_size=1000, overlap=200)
        embedder = LocalEmbedder(model_name="BAAI/bge-small-en-v1.5")
        vectors = embedder.embed_documents([c.text for c in chunks])

        store = QdrantVectorStore(
            collection_name="test_rerank_uav",
            vector_size=embedder.embedding_dim,
            storage_path=":memory:",
        )
        store.upsert_chunks(chunks, vectors)
        hybrid = HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25_retriever=BM25Retriever(chunks),
        )

        candidates = hybrid.search("TD-MPC actuation fluctuation wind", top_k=6, candidate_k=10)
        final_hits = reranker.rerank("TD-MPC actuation fluctuation wind", candidates, top_k=3)

        assert len(final_hits) == 3
        assert "rerank_score" in final_hits[0]
        assert final_hits[0]["citation"].startswith("[129466.pdf, Page ")