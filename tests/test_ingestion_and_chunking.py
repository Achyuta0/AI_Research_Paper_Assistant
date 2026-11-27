from pathlib import Path
import pytest
from src.chunking.chunking import chunk_text
from src.ingestion.pdf_loader import load_pdf


class TestChunkText:
    def test_empty_text_returns_empty_list(self):
        assert chunk_text("", chunk_size=100, overlap=20) == []

    def test_text_shorter_than_chunk_size(self):
        text = "Short research abstract."
        assert chunk_text(text, chunk_size=100, overlap=20) == [text]

    def test_exact_chunk_size(self):
        text = "a" * 50
        assert chunk_text(text, chunk_size=50, overlap=10) == [text]

    def test_overlapping_chunks_preserve_boundaries(self):
        text = "0123456789"
        assert chunk_text(text, chunk_size=4, overlap=2) == ["0123", "2345", "4567", "6789"]

    def test_zero_overlap(self):
        text = "abcdefgh"
        assert chunk_text(text, chunk_size=3, overlap=0) == ["abc", "def", "gh"]

    @pytest.mark.parametrize(
        "chunk_size,overlap",
        [
            (0, 0),    # non-positive chunk_size
            (-5, 0),   # negative chunk_size
            (10, -1),  # negative overlap
            (10, 10),  # overlap == chunk_size (infinite loop risk)
            (10, 15),  # overlap > chunk_size
        ],
    )
    def test_invalid_parameters_raise_value_error(self, chunk_size, overlap):
        with pytest.raises(ValueError):
            chunk_text("sample text", chunk_size=chunk_size, overlap=overlap)


class TestPdfLoader:
    def test_missing_file_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_pdf("does_not_exist.pdf")

    def test_load_sample_pdf(self):
        sample_pdf = Path("src/ingestion/docs/129466.pdf")
        pages = load_pdf(sample_pdf)
        assert len(pages) == 13
        assert pages[0]["source"] == "129466.pdf"
        assert pages[0]["page"] == 1
        assert "Fixed-Wing UAV" in pages[0]["text"]