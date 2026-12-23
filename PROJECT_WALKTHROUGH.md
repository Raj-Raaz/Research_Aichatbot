# Research Paper Assistant: Project Walkthrough

## 1. What the project does

This project is a question-answering assistant for a collection of 50 arXiv research papers. A user asks a question in plain English. The system searches the papers, sends the most relevant passages to a language model, and returns an answer with numbered citations. In the web interface, a citation can be opened to see the source passage and highlighted area on the original PDF.

The main goal is to make answers useful and checkable: the answer is grounded in retrieved paper text, and the user can inspect where that text came from.

## 2. The workflow at a glance

```mermaid
flowchart TD
    A[50 research paper PDFs] --> B[Extract text blocks and page positions]
    B --> C[Clean text and order columns]
    C --> D[Group blocks into chunks]
    D --> E[Create dense and BM25 vectors]
    E --> F[(Qdrant paper collection)]

    Q[User question] --> G{Similar answer in cache?}
    G -- Yes --> H[Return cached answer]
    G -- No --> I[Embed question for dense and BM25 search]
    F --> J[Hybrid search with Reciprocal Rank Fusion]
    I --> J
    J --> K[Optional cross-encoder reranking]
    K --> L[Keep up to five passages]
    L --> M[LLM writes answer with numbered source markers]
    M --> N[Validate markers and attach source metadata]
    N --> O[Save eligible answer in cache]
    N --> P[Streamlit UI or FastAPI response]
    P --> R[Show answer, paper/page, and PDF highlights]

    S[Evaluation questions with paper/page labels] --> T[Measure retrieval, answer grounding, and citations]
    F --> T
```

There are two separate workflows: **indexing** prepares the papers before people ask questions; **question answering** runs each time a user submits a question. Evaluation checks the quality of both.

## 3. Indexing workflow: prepare the papers

1. **Read PDFs.** `src/pdf_parser.py` opens each PDF with PyMuPDF and extracts text blocks. Each block keeps its page number and bounding box (the rectangle describing its position on the page).
2. **Clean and order text.** It normalizes Unicode, joins broken words at line breaks, removes blocks near page margins, and applies a basic left/right column ordering heuristic. This is designed for research papers, but it is still a heuristic rather than a full layout parser.
3. **Make chunks.** `src/chunker.py` removes content after a heading named “References,” drops very short blocks, and groups the remaining blocks until a chunk reaches roughly 1,200 characters. A chunk retains its source blocks so the original page positions remain available.
4. **Make searchable vectors.** `src/embeddings.py` creates two representations for each chunk:
   - A **dense vector** from `BAAI/bge-small-en-v1.5`, which helps find passages with similar meaning.
   - A **sparse BM25 vector**, which helps match exact words, names, and technical terms.
5. **Store in Qdrant.** `src/indexer.py` stores both vectors and a payload containing the paper filename, chunk text, page, and block bounding boxes. The collection is named `papers`. Deterministic point IDs make indexing the same paper repeatable without adding duplicate points.

The paper PDFs are expected under `data/papers`. The README also references a paper-download module, but that module is not present in the current `src` directory; the 50 PDFs are already present in this workspace.

## 4. Question-answering workflow

1. **Check the answer cache.** `src/generator.py` calls `src/cache.py` first. The cache embeds the new question and looks for the nearest stored question in a separate Qdrant collection called `answer_cache`. If similarity passes the configured threshold, it returns the saved answer and skips retrieval and the LLM call.
2. **Search both ways.** On a cache miss, `src/retriever.py` searches the dense and sparse indexes. In hybrid mode, it merges their rankings using Reciprocal Rank Fusion (RRF). RRF combines ranks rather than comparing raw dense and BM25 scores, which are on different scales.
3. **Optionally rerank.** The current configuration enables a BGE cross-encoder reranker. It scores each candidate against the question and selects the best five. This is more computationally expensive than vector search, so it is a quality/latency trade-off.
4. **Build a grounded prompt.** The generator labels the selected passages `[1]` through `[5]`, including each paper filename and page. Its system instructions tell the model to answer only from those sources, cite claims, and use a fixed “I could not find this in the papers.” response when the passages do not contain the answer.
5. **Map citation numbers back to evidence.** `src/citations.py` reads bracketed source numbers from the generated answer and maps valid numbers to the retrieved passage metadata. This gives the UI/API the paper, page, text, and block positions needed to show evidence.
6. **Cache eligible results.** The answer is cached when it has at least one recognized citation, or when it is the fixed not-found response. This avoids caching arbitrary answers that did not cite a retrieved source.
7. **Show the result.** `app.py` is the Streamlit interface. It displays the answer and can render a PDF page with the source block rectangles highlighted. `api.py` exposes the same answer logic through `POST /ask` and a health check at `GET /health`.

## 5. Evaluation workflow

The evaluation folder contains 20 hand-written questions. Each question is labeled with the expected paper and page or pages.

- `eval/retrieval_eval.py` compares dense, sparse, hybrid, and hybrid-plus-reranking search. **Hit@5** asks whether a matching labeled paper/page appears in the first five results. **MRR** rewards finding the first matching result closer to rank one.
- `eval/generation_eval.py` produces answers and measures **citation hit** (whether any cited source matches the labeled paper/page), **citation precision** (the share of cited sources that match), plus Ragas faithfulness and context precision scores. It saves generated outputs and scores in `eval`.
- `eval/tune_cache.py` compares embedding similarity for a small set of paraphrase pairs and near-miss pairs to help choose a cache threshold.

The README reports hybrid retrieval at 1.00 Hit@5 and 0.77 MRR on this small 20-question set. It reports generation faithfulness at 0.91, context precision at 0.84, citation hit at 0.55, and citation precision at 0.79 for the hybrid setup. These are project-reported benchmark results, not a guarantee of performance on new questions. The small, manually written benchmark makes the results useful as a first check, not a broad quality claim.

## 6. How to run it

The README's intended local setup is:

1. Put the Groq API key in `.env`.
2. Start the services with `docker compose up -d --build`.
3. Run the indexer with `docker compose run --rm api python -m src.indexer`.
4. Open the Streamlit app at `http://localhost:8501`, or the API documentation at `http://localhost:8000/docs`.

Docker Compose starts Qdrant, the API, and the UI. Qdrant stores its data in a named volume; the paper directory is mounted into the app containers. Embedding model files are kept in a separate model-cache volume.

## 7. Important implementation details to explain in an interview

- **Why hybrid search?** Dense retrieval can understand paraphrases but can miss exact technical strings. BM25 is strong for exact terms but weaker on paraphrases. RRF combines their strengths.
- **Why preserve PDF bounding boxes?** A citation is more useful when a person can verify it in the source document. Keeping block positions during ingestion lets the UI highlight the evidence later.
- **Why use a cache threshold?** Similar questions can reuse an answer and avoid an LLM call, but a loose threshold can return an answer to a subtly different question. The threshold is a precision-versus-speed choice.
- **Why evaluate retrieval separately from generation?** If the right passage is not retrieved, the model has little chance of answering correctly. Separate retrieval metrics help isolate search problems from answer-writing problems.
- **Why keep reranking optional?** It adds a model and latency. The README's measured reranking results do not show a clear overall benefit, so its use should be guided by the current benchmark and deployment needs.

## 8. Current settings and documentation differences

The source code is the runtime truth. The deployment-ready configuration now defaults `USE_RERANKER` to false (it can be enabled with a setting) and uses `CACHE_THRESHOLD = 0.92`. The README says reranking is off by default and describes a cache threshold of 0.95. The reported cache timing/threshold and reranker result tables therefore may describe an earlier configuration. Confirm the setting used before quoting those numbers in a resume or demo. See [DEPLOY_STREAMLIT.md](DEPLOY_STREAMLIT.md) for the hosting setup.

There is another citation detail to understand: a chunk can contain blocks from more than one page. The stored `page` value is the first block's page, while the bounding boxes retain page numbers for every block. The UI highlights all retained block pages for a citation, but the citation label itself uses that first page. The PDF parser also does not extract image-only text with OCR, and tables/equations may be imperfect as plain text.

## 9. Resume-ready description

**Research Paper Assistant | Python, FastAPI, Streamlit, Qdrant, PyMuPDF, FastEmbed, Groq**

Built a retrieval-augmented question-answering app over 50 arXiv papers, combining dense and BM25 search with Reciprocal Rank Fusion and optional cross-encoder reranking. Preserved PDF page and text-block positions to provide numbered citations with highlighted source passages, and added a semantic answer cache plus retrieval, grounding, and citation evaluation.

If you include metrics, state the benchmark size and configuration: “On a 20-question benchmark, hybrid retrieval reached 1.00 Hit@5 and 0.77 MRR.” Verify the reranker/cache settings before attaching other reported scores, because the README and runtime configuration currently differ.

## 10. A short interview explanation

“I built a research-paper assistant that answers questions from 50 arXiv PDFs. I extract and clean text while keeping the page layout positions, then split it into chunks and index each chunk with both semantic embeddings and BM25. For a question, the app checks a semantic cache first; if there is no safe match, it combines dense and keyword search with rank fusion, optionally reranks the passages, and asks the language model to answer from those sources with numbered citations. The UI connects each citation back to the paper and highlights the source on the PDF. I evaluated retrieval and answer quality on a small labeled question set, and the main next step is improving citation accuracy and expanding the benchmark.”
