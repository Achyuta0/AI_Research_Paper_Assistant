import pytest
from src.chunking.chunking import chunk_pages
from src.ingestion.pdf_loader import load_pdf
from src.models.schemas import DocumentChunk, generate_chunk_id
from src.retrieval.bm25_retriever import BM25Retriever, tokenize


class TestBM25Retriever:
    def test_tokenize_preserves_hyphenated_acronyms(self):
        tokens = tokenize("Evaluating TD-MPC vs. PID in ICINCO 2024!")
        assert tokens == ["evaluating", "td-mpc", "vs", "pid", "in", "icinco", "2024"]

    def test_exact_acronym_match_ranks_first(self):
        chunks = [
            DocumentChunk(
                chunk_id=generate_chunk_id("uav.pdf", 1, 0),
                source="uav.pdf",
                page=1,
                chunk_index=0,
                text="Standard PID controllers struggle with nonlinear aerodynamics.",
            ),
            DocumentChunk(
                chunk_id=generate_chunk_id("uav.pdf", 1, 1),
                source="uav.pdf",
                page=1,
                chunk_index=1,
                text="The TD-MPC agent minimizes actuation fluctuation under wind gusts.",
            ),
        ]
        retriever = BM25Retriever(chunks)
        results = retriever.search("TD-MPC actuation fluctuation", top_k=2)

        assert len(results) == 1  # first chunk has 0 token overlap with query
        assert results[0]["chunk_index"] == 1
        assert "TD-MPC" in results[0]["text"]

    def test_empty_corpus_returns_empty_list(self):
        retriever = BM25Retriever([])
        assert retriever.search("reinforcement learning") == []

    @pytest.mark.parametrize("bad_query", ["", "   "])
    def test_empty_query_raises_value_error(self, bad_query):
        retriever = BM25Retriever([])
        with pytest.raises(ValueError):
            retriever.search(bad_query)

    def test_bm25_on_sample_pdf_doi_lookup(self):
        pages = load_pdf("src/ingestion/docs/129466.pdf")
        chunks = chunk_pages(pages, chunk_size=1000, overlap=200)
        retriever = BM25Retriever(chunks)

        # Exact DOI lookup — a classic case where keyword search shines
        results = retriever.search("10.5220/0012946600003822", top_k=2)
        assert len(results) >= 1
        assert results[0]["page"] == 1