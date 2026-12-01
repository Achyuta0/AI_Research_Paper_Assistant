import pytest
from src.chunking.chunking import chunk_pages
from src.embedding.embedder import LocalEmbedder
from src.ingestion.pdf_loader import load_pdf
from src.models.schemas import DocumentChunk, generate_chunk_id
from src.retrieval.vector_store import QdrantVectorStore


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    """Loads the local embedding model once per test module to avoid repeated model reloads."""
    return LocalEmbedder(model_name="BAAI/bge-small-en-v1.5")


class TestChunkIdsAndMetadata:
    def test_deterministic_chunk_id_is_consistent(self):
        id1 = generate_chunk_id("paper.pdf", page=1, chunk_index=0)
        id2 = generate_chunk_id("paper.pdf", page=1, chunk_index=0)
        id3 = generate_chunk_id("paper.pdf", page=1, chunk_index=1)
        assert id1 == id2
        assert id1 != id3

    def test_chunk_pages_skips_blank_pages_and_attaches_metadata(self):
        pages = [
            {"source": "paper.pdf", "page": 1, "text": "   "},
            {"source": "paper.pdf", "page": 2, "text": "Reinforcement learning for UAV control."},
        ]
        chunks = chunk_pages(pages, chunk_size=100, overlap=20)
        assert len(chunks) == 1
        assert chunks[0].source == "paper.pdf"
        assert chunks[0].page == 2
        assert chunks[0].chunk_index == 0


class TestLocalEmbedder:
    def test_embed_documents_dimensions_and_empty_input(self, embedder: LocalEmbedder):
        assert embedder.embed_documents([]) == []
        vectors = embedder.embed_documents(["UAV attitude control", "Model predictive control"])
        assert len(vectors) == 2
        assert len(vectors[0]) == embedder.embedding_dim == 384

    def test_empty_query_raises_value_error(self, embedder: LocalEmbedder):
        with pytest.raises(ValueError):
            embedder.embed_query("   ")


class TestQdrantPipeline:
    def test_idempotent_upsert_and_similarity_search(self, embedder: LocalEmbedder):
        store = QdrantVectorStore(
            collection_name="test_papers",
            vector_size=embedder.embedding_dim,
            storage_path=":memory:",
        )
        chunks = [
            DocumentChunk(
                chunk_id=generate_chunk_id("uav.pdf", 1, 0),
                source="uav.pdf",
                page=1,
                chunk_index=0,
                text="Temporal Difference Model Predictive Control outperforms PID under wind gusts.",
            ),
            DocumentChunk(
                chunk_id=generate_chunk_id("uav.pdf", 2, 0),
                source="uav.pdf",
                page=2,
                chunk_index=0,
                text="Bananas and tropical fruits require warm climates.",
            ),
        ]
        vectors = embedder.embed_documents([c.text for c in chunks])

        # Upsert twice to verify idempotency (point count must stay 2, not 4)
        store.upsert_chunks(chunks, vectors)
        store.upsert_chunks(chunks, vectors)
        assert store.client.count("test_papers").count == 2

        query_vec = embedder.embed_query("How does TD-MPC perform in wind disturbances?")
        results = store.similarity_search(query_vec, top_k=1)
        assert len(results) == 1
        assert results[0]["source"] == "uav.pdf"
        assert results[0]["page"] == 1
        assert "Temporal Difference Model Predictive Control" in results[0]["text"]

    def test_end_to_end_pdf_ingestion_and_retrieval(self, embedder: LocalEmbedder):
        pages = load_pdf("src/ingestion/docs/129466.pdf")
        chunks = chunk_pages(pages, chunk_size=1000, overlap=200)
        vectors = embedder.embed_documents([c.text for c in chunks])

        store = QdrantVectorStore(
            collection_name="e2e_uav_paper",
            vector_size=embedder.embedding_dim,
            storage_path=":memory:",
        )
        inserted = store.upsert_chunks(chunks, vectors)
        assert inserted == len(chunks)

        query_vec = embedder.embed_query("What control methods are compared against PID?")
        hits = store.similarity_search(query_vec, top_k=3)
        assert len(hits) == 3
        assert hits[0]["score"] > 0.5
        assert hits[0]["source"] == "129466.pdf"