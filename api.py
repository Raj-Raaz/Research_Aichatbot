import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from groq import APIConnectionError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field, FiniteFloat

app = FastAPI(title="Research Paper Assistant")

logger = logging.getLogger(__name__)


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


class HighlightRequest(BaseModel):
    paper: str
    page: int = Field(ge=1)
    bboxes: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]] = Field(
        min_length=1, max_length=40
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(body: Question) -> dict:
    start = time.perf_counter()

    try:
        from src.generator import answer

        result = answer(body.question)

    except RateLimitError:
        logger.warning("Groq API rate limit reached")
        raise HTTPException(
            status_code=429,
            detail="LLM rate limit reached, try again later",
        ) from None

    except APITimeoutError:
        logger.warning("Groq API request timed out")
        raise HTTPException(
            status_code=504,
            detail="LLM request timed out",
        ) from None

    except APIConnectionError:
        logger.warning("Groq API connection failed")
        raise HTTPException(
            status_code=503,
            detail="LLM service temporarily unavailable",
        ) from None

    except Exception:
        logger.exception("Answer generation failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer",
        ) from None

    result["latency_ms"] = round((time.perf_counter() - start) * 1000)

    return result


@app.get("/ready")
def readiness() -> dict[str, str]:
    try:
        from src.config import COLLECTION
        from src.db import client

        if not os.getenv("GROQ_API_KEY"):
            raise HTTPException(
                status_code=503,
                detail="Groq API key not configured",
            )

        if not client.collection_exists(COLLECTION):
            raise HTTPException(
                status_code=503,
                detail="Collection not found",
            )

        if client.count(COLLECTION).count == 0:
            raise HTTPException(
                status_code=503,
                detail="No documents indexed",
            )

        return {"status": "ready"}

    except HTTPException:
        raise

    except Exception:
        logger.exception("Readiness check failed")
        raise HTTPException(
            status_code=503,
            detail="Vector database unavailable",
        ) from None


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(Path(__file__).resolve().parent / "frontend" / "index.html")


@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parent / "frontend" / "index.html")


@app.post("/highlight")
def highlight(body: HighlightRequest):
    import pymupdf

    from src.config import PAPERS_DIR
    from src.highlight import render_page

    papers_dir = PAPERS_DIR.resolve()
    pdf_path = (papers_dir / body.paper).resolve()

    if pdf_path.parent != papers_dir or pdf_path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Invalid PDF path")

    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Paper not found")

    with pymupdf.open(pdf_path) as doc:
        if body.page > len(doc):
            raise HTTPException(status_code=400, detail="Invalid page number")

    for x0, y0, x1, y1 in body.bboxes:
        if x0 >= x1 or y0 >= y1:
            raise HTTPException(status_code=400, detail="Invalid bounding box")

    image = render_page(
        pdf_path,
        body.page,
        [list(box) for box in body.bboxes],
    )

    return Response(content=image, media_type="image/png")
