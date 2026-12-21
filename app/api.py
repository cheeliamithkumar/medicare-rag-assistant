"""REST API for the assistant.

Run:   uvicorn app.api:app --reload
Docs:  http://localhost:8000/docs
"""
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag import config
from rag.pipeline import RAGPipeline

app = FastAPI(title="Medicare Policy Q&A Assistant", version="1.0")


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["What drugs are excluded from Part D?"])


class Source(BaseModel):
    n: int
    title: str
    page: int
    url: str


class AnswerOut(BaseModel):
    answer: str
    sources: list[Source]
    cited: list[int]
    refused: bool
    not_found: bool
    grounded: bool


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()  # loaded once, on the first request


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "retrieval_mode": config.RETRIEVAL_MODE, "llm_backend": config.LLM_BACKEND}


@app.post("/ask", response_model=AnswerOut)
def ask(body: Question) -> AnswerOut:
    a = get_pipeline().ask(body.question)
    return AnswerOut(
        answer=a.answer,
        sources=[Source(**{k: s[k] for k in ("n", "title", "page", "url")}) for s in a.sources],
        cited=a.cited,
        refused=a.refused,
        not_found=a.not_found,
        grounded=a.grounded,
    )
