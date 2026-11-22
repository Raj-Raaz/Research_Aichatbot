import time

from fastapi import FastAPI, HTTPException
from groq import RateLimitError
from pydantic import BaseModel, Field

from src.generator import answer

app = FastAPI(title="Research Paper Assistant")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Block(BaseModel):
    page: int
    bbox: list[float]


class Citation(BaseModel):
    number: int
    paper: str
    page: int
    text: str
    blocks: list[Block]


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    cached: bool
    similarity: float | None = None
    latency_ms: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(body: Question) -> dict:
    start = time.perf_counter()
    try:
        result = answer(body.question)
    except RateLimitError:
        raise HTTPException(429, "LLM rate limit reached, try again later") from None

    result["latency_ms"] = round((time.perf_counter() - start) * 1000)
    return result