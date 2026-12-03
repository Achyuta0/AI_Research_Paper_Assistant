import pytest
from src.chunking.chunking import chunk_pages
from src.embedding.embedder import LocalEmbedder
from src.ingestion.pdf_loader import load_pdf
from src.models.schemas import DocumentChunk, generate_chunk_id
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_store import QdrantVectorStore


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    return LocalEmbedder(model_name="BAAI/bge-small-en-v1.5")


class TestReciprocalRankFusion:
    def test_rrf_boosts_chunk_appearing_in_both_lists(self):
        dense = [
            {"chunk_id": "c1", "source": "a.pdf", "page": 1, "chunk_index": 0, "text": "A", "score": 0.9},
            {"chunk_id": "c2", "source": "a.pdf", "page": 1, "chunk_index": 1, "text": "B", "score": 0.8},
        ]
        sparse = [
            {"chunk_id": "c2", "source": "a.pdf", "page": 1, "chunk_index": 1, "text": "B", "score": 12.0},
            {"chunk_id": "c3", "source": "a.pdf", "page": 2, "chunk_index": 0, "text": "C", "score": 8.0},
        ]
        fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60, top_k=3)

        assert [item["chunk_id"] for item in fused] == ["c2", "c1", "c3"]
        assert fused[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)


class TestMetadataFilteringAndHybridSearch:
    def test_metadata_filter_restricts_by_source_and_page(self, embedder: LocalEmbedder):
        chunks = [
            DocumentChunk(
                chunk_id=generate_chunk_id("paper_a.pdf", 1, 0),
                source="paper_a.pdf",
                page=1,
                chunk_index=0,
                text="TD-MPC policy learning in turbulent wind conditions.",
            ),
            DocumentChunk(
                chunk_id=generate_chunk_id("paper_b.pdf", 1, 0),
                source="paper_b.pdf",
                page=1,
                chunk_index=0,
                text="TD-MPC policy learning in turbulent wind conditions.",
            ),
            DocumentChunk(
                chunk_id=generate_chunk_id("paper_a.pdf", 2, 0),
                source="paper_a.pdf",
                page=2,
                chunk_index=0,
                text="TD-MPC policy learning in turbulent wind conditions.",
            ),
        ]
        vectors = embedder.embed_documents([c.text for c in chunks])
        store = QdrantVectorStore(
            collection_name="test_filtered_hybrid",
            vector_size=embedder.embedding_dim,
            storage_path=":memory:",
        )
        store.upsert_chunks(chunks, vectors)
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(embedder=embedder, vector_store=store, bm25_retriever=bm25)

        results = hybrid.search("TD-MPC turbulent wind", top_k=5, source="paper_a.pdf", page=2)
        assert len(results) == 1
        assert results[0]["source"] == "paper_a.pdf"
        assert results[0]["page"] == 2

    def test_hybrid_search_on_sample_pdf(self, embedder: LocalEmbedder):
        pages = load_pdf("src/ingestion/docs/129466.pdf")
        chunks = chunk_pages(pages, chunk_size=1000, overlap=200)
        vectors = embedder.embed_documents([c.text for c in chunks])

        store = QdrantVectorStore(
            collection_name="test_hybrid_uav",
            vector_size=embedder.embedding_dim,
            storage_path=":memory:",
        )
        store.upsert_chunks(chunks, vectors)
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(embedder=embedder, vector_store=store, bm25_retriever=bm25)

        results = hybrid.search("TD-MPC actuation fluctuation wind", top_k=3)
        assert len(results) == 3
        assert "rrf_score" in results[0]
        assert results[0]["source"] == "129466.pdf"