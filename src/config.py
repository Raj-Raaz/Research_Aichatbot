import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
PAPERS_DIR = ROOT_DIR / "data" / "papers"

PAGE_MARGIN = 50

CHUNK_MAX_CHARS = 1200
MIN_BLOCK_WORDS = 4

COLLECTION = "papers"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
DENSE_SIZE = 384

RERANK_MODEL = "BAAI/bge-reranker-base"
RETRIEVE_K = 30

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

LLM_MODEL = "openai/gpt-oss-120b"
FINAL_K = 5
USE_RERANKER = os.getenv("USE_RERANKER", "false").lower() == "true"

CACHE_COLLECTION = "answer_cache"
CACHE_THRESHOLD = 0.92


JUDGE_MODEL = "openai/gpt-oss-120b"
