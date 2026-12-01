import uuid
from pydantic import BaseModel, Field


def generate_chunk_id(source: str, page: int, chunk_index: int) -> str:
    """Generates a deterministic UUIDv5 from document source, page number, and chunk index."""
    raw_key = f"{source}:{page}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_key))


class DocumentChunk(BaseModel):
    """Validated data contract for a single text chunk and its citation metadata."""
    chunk_id: str
    source: str
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)