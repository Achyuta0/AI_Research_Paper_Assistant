from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse

from src.chunking.chunking import chunk_pages
from src.embedding.embedder import LocalEmbedder
from src.generation.rag_pipeline import GroqGenerator, RAGPipeline
from src.ingestion.pdf_loader import ALLOWED_EXTENSIONS, load_document
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import QdrantVectorStore

UPLOAD_DIR = Path("data/uploads")
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB

_pipeline: RAGPipeline | None = None
_uploaded_files: set[str] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads ML models and RAG components once when the server starts."""
    global _pipeline
    embedder = LocalEmbedder()
    vector_store = QdrantVectorStore()
    bm25 = BM25Retriever(chunks=[])
    hybrid = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_retriever=bm25,
    )
    reranker = CrossEncoderReranker()
    generator = GroqGenerator()
    _pipeline = RAGPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        generator=generator,
    )
    yield
    _pipeline = None


app = FastAPI(title="Research Paper RAG API", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    source: str | None = None
    page: int | None = Field(default=None, ge=1)


def get_pipeline() -> RAGPipeline:
    if _pipeline is None:
        raise RuntimeError("RAG pipeline is not initialized")
    return _pipeline

@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def list_documents():
    return {"documents": sorted(_uploaded_files)}


@app.post("/ask")
def ask(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    return pipeline.ask(
        question=req.question,
        source=req.source,
        page=req.page,
    )


@app.post("/upload")
def upload_file(
    file: UploadFile,
    pipeline: RAGPipeline = Depends(get_pipeline),
):
    safe_name = Path(file.filename or "").name
    ext = Path(safe_name).suffix.lower()
    if not safe_name or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    data = file.file.read()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOAD_DIR / safe_name
    save_path.write_bytes(data)

    pages = load_document(save_path)
    chunks = chunk_pages(pages)
    if chunks:
        retriever = pipeline.hybrid_retriever
        vectors = retriever.embedder.embed_documents([c.text for c in chunks])
        retriever.vector_store.upsert_chunks(chunks, vectors)
        retriever.bm25_retriever.add_chunks(chunks)

    _uploaded_files.add(safe_name)
    return {"filename": safe_name, "chunks_added": len(chunks)}