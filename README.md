# rag-arXiv — Research Paper Assistant

A retrieval-augmented generation (RAG) backend for asking technical questions about machine learning, NLP, and large language model research papers. It retrieves relevant passages from a collection of 50 arXiv papers and generates answers with source citations, PDF page numbers, and bounding-box metadata.

The project combines hybrid retrieval, optional cross-encoder reranking, and semantic caching. It is served through FastAPI and runs locally using Docker Compose.

## Features

- **PDF processing:** column-aware text extraction, reference-section filtering, chunking, and page-level metadata using PyMuPDF.

- **Hybrid retrieval:** dense BGE embeddings and sparse BM25 search, combined using Reciprocal Rank Fusion (RRF) in Qdrant.

- **Optional reranking:** BGE cross-encoder reranks the top 30 candidates and selects the top 5 passages.

- **Grounded generation:** GPT-OSS 120B through Groq, with source citations and prompt-based abstention when evidence is insufficient.

- **Semantic cache:** stores eligible cited answers in a separate Qdrant collection and matches similar questions using cosine similarity.

- **API and reliability:** Pydantic request validation, health/readiness endpoints, latency tracking, request timeouts, retries, and error handling.

- **Evaluation and CI:** retrieval and generation benchmarks, cache performance measurement, automated tests, Ruff, and GitHub Actions.

## Architecture

```mermaid
flowchart TD
    subgraph Indexing[Document indexing]
        PDF[Research PDFs] --> Parse[PDF extraction and chunking]
        Parse --> Embed[Dense BGE and sparse BM25 embeddings]
        Embed --> Papers[(Qdrant: papers)]
    end

    User[User question] --> API[FastAPI]
    API --> CacheSearch[Semantic cache lookup]
    CacheSearch --> Cache[(Qdrant: answer_cache)]
    CacheSearch --> Hit{Cache hit?}
    Hit -->|Yes| Result[Answer and citations]
    Hit -->|No| Retrieval[Hybrid retrieval with RRF]
    Papers --> Retrieval
    Retrieval --> Ranking[Optional cross-encoder reranking]
    Ranking --> Context[Top 5 passages]
    Context --> LLM[Groq: GPT-OSS 120B]
    LLM --> Citations[Citation extraction]
    Citations --> Result
    Citations -->|Eligible response| Cache
```

The document index stores dense and sparse vectors alongside the paper filename, text, page number, and bounding boxes. On a cache miss, the retrieval pipeline supplies the selected passages to the LLM. Valid citation markers are mapped back to the retrieved passages in the response.

## Technology stack

| Component | Technology |
| - | - |
| Language | Python 3.12 |
| API | FastAPI, Pydantic, Uvicorn |
| PDF processing | PyMuPDF |
| Dense embeddings | FastEmbed, `BAAI/bge-small-en-v1.5` |
| Sparse retrieval | `Qdrant/bm25` |
| Vector database | Qdrant |
| Reranker | `BAAI/bge-reranker-base` |
| LLM | Groq, `openai/gpt-oss-120b` |
| Evaluation | RAGAS, custom retrieval and latency scripts |
| Testing and CI | pytest, Ruff, GitHub Actions |
| Containerization | Docker, Docker Compose |

## Evaluation

### Retrieval quality

The retrieval benchmark contains 60 questions covering all 50 research papers. Each question has a labeled paper and relevant PDF page(s), a reference answer, and a question category.

| Retrieval method | Hit\@5 | MRR\@5 |
| - | -: | -: |
| Dense | 0.70 | 0.46 |
| Sparse (BM25) | 0.90 | **0.78** |
| Hybrid (RRF) | 0.90 | 0.64 |
| Hybrid + reranking | **0.95** | 0.74 |

Hit\@5 measures whether the top five retrieved chunks contain at least one labeled source. MRR\@5 measures the reciprocal rank of the first matching chunk, averaged over the questions.

Compared with dense retrieval, hybrid retrieval with reranking increased Hit\@5 from 70% to 95% and MRR\@5 from 0.46 to 0.74. Sparse retrieval achieved the highest MRR. Hybrid retrieval remains the default; reranking can be enabled when desired.

### Answer generation

Preliminary results on the first 10 benchmark questions:

| Metric | Hybrid | Hybrid + reranking |
| - | -: | -: |
| Citation hit rate | 0.70 | 0.60 |
| Citation precision | 0.53 | 0.73 |
| RAGAS faithfulness | 0.90 | N/A |
| RAGAS context precision (without reference) | 0.84 | N/A |

One hybrid RAGAS job timed out, and the reranked run did not return valid RAGAS scores. The available RAGAS averages are therefore preliminary. Citation metrics measure agreement with labeled paper/page references, not claim-level entailment. Saved generation outputs are available in `eval/`.

### Semantic cache performance

After investigating Qdrant connectivity latency and verifying the local IPv4 connection, a repeated-question benchmark produced the following results:

| Metric | Result |
| - | -: |
| Average uncached response | 1.152 s |
| Average cached response | 0.043 s |
| Latency reduction | 96.23% |
| Speedup | 26.54x |

This benchmark measures direct application-function calls on three successful cached/uncached pairs out of five attempted questions. It excludes cache population time and does not represent HTTP load testing or paraphrased-query cache accuracy. The evaluation dataset is AI-curated from the source PDFs, not an independently human-validated benchmark.

## Getting started

### Requirements

- Python 3.12 for host-side evaluation and development

- Docker and Docker Compose

- A Groq API key

- Research PDFs in `data/papers/`

Clone the repository:

```bash
git clone https://github.com/Raj-Raaz/Research_Aichatbot.git
cd Research_Aichatbot
```

Create a local `.env` from `.env.example`. On PowerShell:

```powershell
Copy-Item .env.example .env
```

On Linux or macOS, use `cp .env.example .env`.

Set the configuration values in `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
LLM_MODEL=openai/gpt-oss-120b
QDRANT_URL=http://127.0.0.1:6333
QDRANT_API_KEY=
USE_RERANKER=false
```

Never commit your actual `.env` file. Docker Compose overrides the Qdrant URL to `http://qdrant:6333` inside the API container. A Qdrant API key is not needed for the supplied local instance.

### Run with Docker Compose

```bash
docker compose up -d --build
```

Index the PDFs on the first run:

```bash
docker compose exec api python -m src.indexer
```

The first indexing run may take time while the embedding models download and the documents are processed. Qdrant data and model files are stored in Docker volumes. If the paper collection changes, clear the semantic cache manually during maintenance:

```bash
docker compose exec api python -c "from src.cache import clear; clear()"
```

Check the running services:

```bash
docker compose ps
```

Open Swagger UI at [http://localhost:8000/docs](http://localhost:8000/docs). Qdrant is available locally at `http://127.0.0.1:6333`.

To stop the application while retaining its volumes:

```bash
docker compose down
```

## API

| Method | Endpoint | Description |
| - | - | - |
| GET | `/health` | Basic service liveness |
| GET | `/ready` | Checks API key configuration and the indexed Qdrant collection |
| POST | `/ask` | Generates or retrieves a cached answer with citations and latency |

Example request body for `POST /ask`:

```json
{
  "question": "Why does the Transformer use scaled dot-product attention?"
}
```

The response includes `answer`, `citations`, `cached`, `similarity`, and `latency_ms`. Each citation contains the source paper filename, PDF page, text, and bounding-box metadata. Invalid questions and service failures return appropriate HTTP error codes.

## Development and evaluation

Create and activate a Python environment on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Run checks before committing:

```bash
ruff check .
ruff format --check .
python -m pytest -v
```

The CI workflow checks linting and formatting, runs tests, builds the Docker image, and smoke-tests the health endpoint. The offline tests cover API validation, liveness, and citation extraction; they do not require live Groq or Qdrant access.

With the local Qdrant service running and the papers indexed, reproduce the benchmarks:

```bash
python -m eval.retrieval_eval
python -m eval.generation_eval hybrid 10
python -m eval.generation_eval rerank 10
python -m eval.tune_cache
python -m eval.benchmark
```

Omit the `10` argument to evaluate the full 60-question dataset for generation. Generation evaluation consumes Groq quota, including LLM judging calls, and may require additional time depending on rate limits. Raw scores and outputs are written to `eval/` by the generation script.

## Repository structure

```text
Research_Aichatbot/
├── .github/workflows/       # Continuous integration
├── data/papers/             # Research PDF corpus
├── src/                     # PDF parsing, indexing, retrieval, generation and cache
├── eval/                    # Benchmark questions, evaluation scripts and results
├── tests/                   # API and citation tests
├── api.py                   # FastAPI entry point
├── dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
```

## Current scope and limitations

- The system is designed for a fixed research-paper collection. Cache invalidation after document changes is manual.

- Semantic similarity and valid citation markers do not guarantee factual correctness. Multi-document reasoning and abstention have not been evaluated systematically.

- The API and Qdrant are bound to localhost for development. Public deployment with HTTPS, authentication, and request limits has not been completed.

- Continuous integration is implemented; continuous deployment to Oracle Cloud is planned, not yet active.

