import pytest
from src.chunking.chunking import chunk_pages
from src.embedding.embedder import LocalEmbedder
from src.generation.rag_pipeline import (
    GroqGenerator,
    RAGPipeline,
    build_grounded_prompt,
)
from src.ingestion.pdf_loader import load_pdf
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import QdrantVectorStore


class FakeGroundedGenerator:
    """Deterministic offline test double that records prompts without hitting external APIs."""

    def __init__(self) -> None:
        self.call_count = 0
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return "TD-MPC reduces actuation fluctuation under wind disturbances [129466.pdf, Page 1]."


class TestRAGPipeline:
    def test_groq_generator_requires_api_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            GroqGenerator(api_key=None)

    def test_build_grounded_prompt_formats_citations(self):
        evidence = [
            {
                "source": "129466.pdf",
                "page": 2,
                "citation": "[129466.pdf, Page 2]",
                "text": "Sample aerodynamic constraint text.",
            }
        ]
        prompt = build_grounded_prompt("What are the constraints?", evidence)
        assert "Passage 1 [129466.pdf, Page 2]:" in prompt
        assert "Sample aerodynamic constraint text." in prompt
        assert "Question: What are the constraints?" in prompt

    def test_end_to_end_rag_pipeline_and_empty_filter_guard(self):
        pages = load_pdf("src/ingestion/docs/129466.pdf")
        chunks = chunk_pages(pages, chunk_size=1000, overlap=200)
        embedder = LocalEmbedder(model_name="BAAI/bge-small-en-v1.5")
        vectors = embedder.embed_documents([c.text for c in chunks])

        store = QdrantVectorStore(
            collection_name="test_e2e_rag_groq",
            vector_size=embedder.embedding_dim,
            storage_path=":memory:",
        )
        store.upsert_chunks(chunks, vectors)
        hybrid = HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25_retriever=BM25Retriever(chunks),
        )
        reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        fake_llm = FakeGroundedGenerator()

        pipeline = RAGPipeline(hybrid_retriever=hybrid, reranker=reranker, generator=fake_llm, top_k=3)

        # 1. Valid query should retrieve, rerank, and invoke the generator once
        result = pipeline.ask("How does TD-MPC perform under wind disturbances?")
        assert "[129466.pdf, Page 1]" in result.answer
        assert len(result.sources) == 3
        assert result.latency_ms >= 0.0
        assert fake_llm.call_count == 1
        assert "ONLY the provided context passages" in fake_llm.last_system_prompt

        # 2. Non-existent source filter should short-circuit without calling the LLM
        empty_result = pipeline.ask("Any question", source="nonexistent_paper.pdf")
        assert "do not contain sufficient information" in empty_result.answer
        assert empty_result.sources == []
        assert fake_llm.call_count == 1