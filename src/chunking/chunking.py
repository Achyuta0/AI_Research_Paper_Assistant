def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Splits text into overlapping character chunks while preserving whitespace and punctuation."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)
    step = chunk_size - overlap

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        if end == text_length:
            break
        start += step

    return chunks

from typing import Any
from src.models.schemas import DocumentChunk, generate_chunk_id


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[DocumentChunk]:
    """Chunks extracted PDF pages and attaches deterministic IDs and citation metadata."""
    document_chunks: list[DocumentChunk] = []

    for page_data in pages:
        source = page_data["source"]
        page_num = page_data["page"]
        raw_text = page_data["text"]

        if not raw_text or not raw_text.strip():
            continue

        text_slices = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
        for idx, slice_text in enumerate(text_slices):
            if not slice_text.strip():
                continue
            document_chunks.append(
                DocumentChunk(
                    chunk_id=generate_chunk_id(source, page_num, idx),
                    source=source,
                    page=page_num,
                    chunk_index=idx,
                    text=slice_text,
                )
            )

    return document_chunks