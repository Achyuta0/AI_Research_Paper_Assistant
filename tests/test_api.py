from fastapi.testclient import TestClient

from src.api import main
from src.generation.rag_pipeline import RAGResponse

client = TestClient(main.app)


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


class FakeVectorStore:
    def upsert_chunks(self, chunks, vectors) -> int:
        return len(chunks)


class FakeBM25:
    def add_chunks(self, chunks) -> None:
        pass


class FakeHybridRetriever:
    def __init__(self) -> None:
        self.embedder = FakeEmbedder()
        self.vector_store = FakeVectorStore()
        self.bm25_retriever = FakeBM25()


class FakePipeline:
    def __init__(self) -> None:
        self.hybrid_retriever = FakeHybridRetriever()

    def ask(self, question: str, source=None, page=None) -> RAGResponse:
        return RAGResponse(
            question=question,
            answer="Grounded test answer [notes.txt, Page 1].",
            sources=[{"source": source or "notes.txt", "page": page or 1}],
            latency_ms=1.5,
        )


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_ask_valid_question():
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline()
    try:
        res = client.post("/ask", json={"question": "What is RRF?"})
        assert res.status_code == 200
        assert "Grounded test answer" in res.json()["answer"]
    finally:
        main.app.dependency_overrides.clear()


def test_ask_empty_question_returns_422():
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline()
    try:
        res = client.post("/ask", json={"question": ""})
        assert res.status_code == 422
    finally:
        main.app.dependency_overrides.clear()


def test_upload_rejects_unsupported_file():
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline()
    try:
        res = client.post(
            "/upload",
            files={"file": ("malware.exe", b"bad bytes", "application/octet-stream")},
        )
        assert res.status_code == 400
    finally:
        main.app.dependency_overrides.clear()


def test_upload_txt_and_list_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    main._uploaded_files.clear()
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline()
    try:
        res = client.post(
            "/upload",
            files={"file": ("notes.txt", b"Hybrid RAG combines Qdrant and BM25.", "text/plain")},
        )
        assert res.status_code == 200
        assert res.json()["filename"] == "notes.txt"
        assert res.json()["chunks_added"] == 1

        docs_res = client.get("/documents")
        assert docs_res.status_code == 200
        assert docs_res.json() == {"documents": ["notes.txt"]}
    finally:
        main.app.dependency_overrides.clear()

def test_home_serves_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]