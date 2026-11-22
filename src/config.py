import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT_DIR / "data" / "papers"

PAGE_MARGIN = 50 

CHUNK_MAX_CHARS = 1200
MIN_BLOCK_WORDS = 4

QDRANT_URL = "http://localhost:6333"
COLLECTION = "papers"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
DENSE_SIZE = 384

RERANK_MODEL = "BAAI/bge-reranker-base"
RETRIEVE_K = 30
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

LLM_MODEL = "openai/gpt-oss-120b"
FINAL_K = 5
USE_RERANKER = True

CACHE_COLLECTION = "answer_cache"
CACHE_THRESHOLD = 0.92


JUDGE_MODEL = "openai/gpt-oss-120b"