from qdrant_client import QdrantClient

from src.config import QDRANT_API_KEY, QDRANT_URL

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)
