# rag-arXiv — Research Paper Assistant

[![CI/CD Pipeline](https://github.com/Raj-Raaz/Research_Aichatbot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Raj-Raaz/Research_Aichatbot/actions/workflows/ci.yml)

**[Try the live demo](https://8000-agrkmrtlgbcr5jwyhvjmtfpn4m.instabox.tech)** · [Interactive API docs](https://8000-agrkmrtlgbcr5jwyhvjmtfpn4m.instabox.tech/docs) · [CI/CD workflow](.github/workflows/ci.yml)

Ask questions across **50 AI research papers** and check the evidence behind each answer. rag-arXiv retrieves relevant passages, generates an answer with numbered citations and highlights the source text on the original PDF page.

Try asking **“What are the limitations of LoRA?”** Expand a source, then select **View highlighted page** to read the passage in context.

> The demo runs on InstaBox. The first request may take longer while the machine wakes from inactivity.

## How it works

```mermaid
flowchart TD
    A[Research PDFs] --> B[Parse text blocks and retain page coordinates]
    B --> C[Chunk text and build dense and sparse vectors]
    C --> D[(Qdrant paper index)]
    E[Question] --> F{Semantic cache hit?}
    F -->|Yes| G[Return cached answer and citations]
    F -->|No| H[Dense and BM25 search]
    D --> H
    H --> I[Reciprocal Rank Fusion]
    I --> J[Optional cross-encoder reranking]
    J --> K[Top five passages]
    K --> L[Groq generates a cited answer]
    L --> M[Map citation numbers to retrieved passages]
    M --> N[Web interface]
    G --> N
    N -->|Open source| O[Render highlighted PDF page]
```

### Document indexing

PyMuPDF extracts text blocks from each paper. The parser handles two-column reading order, removes margin noise and normalizes text. Each chunk keeps the paper filename, page numbers and bounding boxes of its source blocks. The deployed collection contained **2,466 chunks** at indexing time.

### Retrieval and generation

- **Dense search** uses BGE embeddings to find passages with similar meaning, even when the question uses different wording.
- **BM25 search** helps retrieve exact technical terms such as model names and acronyms.
- **Reciprocal Rank Fusion (RRF)** combines the two ranked lists without comparing their raw scores.
- **Optional reranking** uses a cross-encoder to score question–passage pairs before selecting the final five passages. It is disabled by default to keep inference costs and latency low.
- **Answer generation** sends numbered passages to the LLM through Groq. The prompt asks the model to cite supporting passages and acknowledge insufficient evidence.

### Verifying citations

The application checks that citation numbers refer to retrieved passages. When a reader opens a highlighted source, FastAPI uses the stored coordinates to render the relevant PDF page as a PNG. Rendering happens on demand and requires no additional LLM call.

A valid citation number confirms that the passage exists. Readers can use the highlight to judge whether the passage supports the claim.

### Semantic caching

A separate Qdrant collection stores question embeddings and eligible responses. When a new question meets the similarity threshold, the application returns the cached answer and citations, skipping document retrieval and generation. The interface displays response latency and cache status.

## Evaluation

### Retrieval quality

The evaluation used **20 manually labeled questions** over 50 papers. A result counts as a match when a retrieved chunk comes from the expected paper and includes a labeled page.

| Retrieval method | Hit@5 | MRR@5 |
|---|---:|---:|
| Dense | 0.70 | 0.46 |
| Sparse (BM25) | 0.90 | **0.78** |
| Hybrid (RRF) | 0.90 | 0.64 |
| Hybrid + reranking | **0.95** | 0.74 |

**Hit@5** measures how often at least one match appears in the first five results. **MRR@5** rewards retrieving the first matching passage higher in the list, with zero credit for a miss.

Hybrid search with reranking found a matching passage for **19 of 20 questions**. BM25 achieved the highest MRR@5. The difference between hybrid search with and without reranking was one question, so a larger evaluation set would help assess whether the improvement generalizes.

### Answer and citation quality

Generation evaluation used a 10-question subset, custom citation metrics and Ragas.

| Metric | Hybrid | Hybrid + reranking |
|---|---:|---:|
| Citation hit | 0.70 | 0.60 |
| Citation precision | 0.53 | 0.73 |
| Faithfulness | 0.90 | N/A |
| Context precision without reference | 0.84 | N/A |

One judge call timed out during the hybrid run. The reranked run returned no valid aggregate scores for the two Ragas metrics. Those values are unavailable, so the runs cannot establish which configuration was more faithful.

### Local cache benchmark

| Measurement | Result |
|---|---:|
| Average fresh response | 1,152 ms |
| Average cached response | 43 ms |
| Latency reduction | 96.23% |
| Speedup | 26.54× |

The benchmark compares **three successful fresh/cached pairs** on a local machine. It measures latency when a cache hit occurs. It does not estimate the cache hit rate or typical public demo latency.

## Technology stack

| Component | Technology |
|---|---|
| API and web interface | Python 3.12, FastAPI, HTML, CSS, JavaScript |
| Document processing | PyMuPDF |
| Vector storage and cache | Qdrant |
| Dense and sparse retrieval | BAAI/bge-small-en-v1.5, BM25 |
| Optional reranker | BAAI/bge-reranker-base |
| LLM inference | Groq |
| Evaluation | Ragas, custom retrieval and citation metrics |
| Testing and code quality | pytest, Ruff |
| Deployment | Docker Compose, GitHub Actions, InstaBox |

## Run locally

Install Git, Docker and Docker Compose. You also need a Groq API key.

### 1. Clone the repository

```bash
git clone https://github.com/Raj-Raaz/Research_Aichatbot.git
cd Research_Aichatbot
```

### 2. Configure the environment

Create a `.env` file in the repository root. Replace the placeholder with your Groq API key and choose a model available to your account.

```dotenv
GROQ_API_KEY=your_groq_api_key
LLM_MODEL=openai/gpt-oss-120b
USE_RERANKER=false
```

Keep `.env` out of version control.

### 3. Start the services and index the papers

```bash
docker compose up -d --build
docker compose run --rm api python -m src.indexer
```

Run the indexer when setting up a fresh database. It reads PDFs from `data/papers/`. The initial run downloads the embedding models and may take several minutes. Routine API updates reuse the persistent Qdrant index.

### 4. Check readiness

Open [the readiness endpoint](http://localhost:8000/ready). Once it returns `{"status":"ready"}`, open the [web application](http://localhost:8000) or [interactive API documentation](http://localhost:8000/docs).

If startup fails, inspect the services and recent logs.

```bash
docker compose ps
docker compose logs --tail 50 api qdrant
```

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Open the web interface |
| POST | `/ask` | Return an answer, citations, cache status and latency |
| POST | `/highlight` | Render a PDF page with highlighted text blocks |
| GET | `/health` | Check that the API responds |
| GET | `/ready` | Check Groq key configuration and a nonempty Qdrant collection |
| GET | `/docs` | Explore the interactive API documentation |

### Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is self-attention?"}'
```

The response includes `answer`, `citations`, `cached`, `similarity` and `latency_ms`. Each citation includes the source paper, page, passage text and bounding boxes. The frontend groups these boxes by page before calling `/highlight`.

## Testing and benchmarks

Use a Python 3.12 virtual environment from the repository root.

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
ruff check .
ruff format --check .
python -m pytest tests/ -v
```

The tests cover API health, request validation and citation parsing, including duplicate, combined and invalid citation markers.

Run the following evaluations with Qdrant running, the papers indexed and evaluation dependencies installed. Generation evaluation and fresh answers use Groq API quota.

```bash
python -m eval.retrieval_eval
python -m eval.generation_eval hybrid 10
python -m eval.generation_eval rerank 10
python -m eval.benchmark
```

## CI/CD and deployment

The [GitHub Actions workflow](.github/workflows/ci.yml) validates pull requests and pushes targeting `main`. A successful push to `main` also triggers deployment.

```mermaid
flowchart TD
    A[Pull request or push to main] --> B[Ruff checks and pytest]
    B --> C[Build Docker image]
    C --> D[Start container and check health]
    D -->|Passing pull request| E[Finish CI]
    D -->|Passing push to main| F[Connect to InstaBox]
    F --> G{Tested commit still current?}
    G -->|No| H[Skip outdated deployment]
    G -->|Yes| I[Update checkout and rebuild API]
    I --> J[Check health and readiness]
```

GitHub Actions uses the repository secrets `INSTABOX_API_KEY` and `INSTABOX_MACHINE_ID` to run the deployment on the existing VM. Deployments run one at a time. A failed CI check blocks deployment. A failed health or readiness check marks the deployment job as failed.

Docker Compose runs two services on InstaBox. The API container serves the frontend, retrieves passages, generates answers and renders PDF pages. Qdrant stores the document index and semantic cache in persistent storage. The public HTTPS URL routes to the API on port 8000. Qdrant stays private.

## Repository guide

| Path | Responsibility |
|---|---|
| [api.py](api.py) | FastAPI routes, request models and error handling |
| [frontend/](frontend/) | Question form, answer display and interactive citations |
| [src/pdf_parser.py](src/pdf_parser.py) and [src/indexer.py](src/indexer.py) | PDF extraction, chunking and indexing |
| [src/retriever.py](src/retriever.py) and [src/reranker.py](src/reranker.py) | Search and optional reranking |
| [src/generator.py](src/generator.py) and [src/cache.py](src/cache.py) | Prompt construction, generation and semantic caching |
| [src/citations.py](src/citations.py) and [src/highlight.py](src/highlight.py) | Citation parsing and PDF rendering |
| [eval/](eval/) | Labeled questions, evaluation scripts and benchmarks |
| [tests/](tests/) | Automated API and citation tests |
| [docker-compose.yml](docker-compose.yml) | API and database service configuration |

## Limitations

- The assistant searches a fixed collection of 50 papers. Research outside this collection may be missing.
- Tables, mathematical expressions and complex layouts can lose information during text extraction.
- Semantically similar questions can differ in important details and produce incorrect cache hits.
- The public demo depends on VM availability and Groq quotas. It has no application-level rate limiting.
- Deployment checks detect failures, but recovery currently requires manual intervention.

## Author

**Raj** · BS in Data Science and Applications, IIT Madras · [GitHub](https://github.com/Raj-Raaz)
