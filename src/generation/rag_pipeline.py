import os
import time
from typing import Any, Protocol
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

load_dotenv()

SYSTEM_PROMPT = """You are a rigorous technical research assistant.
Answer the user's question using ONLY the provided context passages.
Rules:
1. Every factual claim MUST include its inline citation tag exactly as provided, e.g. [129466.pdf, Page 4].
2. If the provided context does not contain enough information to answer the question, explicitly state: "The provided documents do not contain sufficient information to answer this question."
3. Do not invent equations, numbers, or external facts not present in the context."""


class ChatGenerator(Protocol):
    """Interface for any LLM generator backend (Groq API or offline test double)."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class GroqGenerator:
    """LLM text generator backed by the Groq free-tier OpenAI-compatible API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
    ) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError("GROQ_API_KEY must be set in environment or passed explicitly")

        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.client = OpenAI(api_key=resolved_key, base_url=base_url)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()


class RAGResponse(BaseModel):
    """Typed output contract returned by the end-to-end RAG pipeline."""

    question: str
    answer: str
    sources: list[dict[str, Any]]
    latency_ms: float = Field(ge=0.0)


def build_grounded_prompt(question: str, evidence_chunks: list[dict[str, Any]]) -> str:
    """Formats reranked evidence passages with their citation tags into a grounded user prompt."""
    context_blocks: list[str] = []
    for idx, item in enumerate(evidence_chunks, start=1):
        citation = item.get("citation") or f"[{item.get('source', 'unknown')}, Page {item.get('page', '?')}]"
        context_blocks.append(f"Passage {idx} {citation}:\n{item['text']}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"Context Passages:\n{joined_context}\n\n"
        f"Question: {question}\n\n"
        "Provide a clear, concise answer grounded strictly in the context passages above with inline citations."
    )


class RAGPipeline:
    """Orchestrates Hybrid Retrieval -> Cross-Encoder Reranking -> Citation-Grounded Generation."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        generator: ChatGenerator,
        candidate_k: int = 10,
        top_k: int = 3,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.generator = generator
        self.candidate_k = candidate_k
        self.top_k = top_k

    def ask(
        self,
        question: str,
        source: str | None = None,
        page: int | None = None,
    ) -> RAGResponse:
        if not question or not question.strip():
            raise ValueError("Question must not be empty")

        start_time = time.perf_counter()

        # Stage 1: Hybrid Dense + BM25 retrieval
        candidates = self.hybrid_retriever.search(
            query=question,
            top_k=max(self.top_k * 2, 6),
            candidate_k=self.candidate_k,
            source=source,
            page=page,
        )

        # Stage 2: Cross-Encoder precision reranking
        top_evidence = self.reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=self.top_k,
        )

        if not top_evidence:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return RAGResponse(
                question=question,
                answer="The provided documents do not contain sufficient information to answer this question.",
                sources=[],
                latency_ms=round(elapsed_ms, 2),
            )

        # Stage 3: Citation-grounded answer synthesis
        user_prompt = build_grounded_prompt(question=question, evidence_chunks=top_evidence)
        answer = self.generator.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return RAGResponse(
            question=question,
            answer=answer,
            sources=top_evidence,
            latency_ms=round(elapsed_ms, 2),
        )