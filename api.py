import os
import time

from fastapi import FastAPI, HTTPException
from groq import RateLimitError
from pydantic import BaseModel, Field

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
    from src.generator import answer

    start = time.perf_counter()

    try:
        result = answer(body.question)

    except RateLimitError:
        raise HTTPException(
            status_code=429, detail="LLM rate limit reached, try again later"
        ) from None

    result["latency_ms"] = round((time.perf_counter() - start) * 1000)

    return result


@app.get("/ready")
def readiness():
    try:
        from src.config import COLLECTION
        from src.db import client

        if not os.getenv("GROQ_API_KEY"):
            raise HTTPException(status_code=503, detail="Groq API key not configured")

        if not client.collection_exists(COLLECTION):
            raise HTTPException(status_code=503, detail="Collection not found")

        if client.count(COLLECTION).count == 0:
            raise HTTPException(status_code=503, detail="No documents indexed")

        return {"status": "ready"}

    except HTTPException:
        raise

    except Exception:
        logger.exception("Readiness check failed")

        raise HTTPException(status_code=503, detail="Vector database unavailable") from None
