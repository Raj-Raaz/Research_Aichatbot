import time
import uuid

from qdrant_client import models

from src.config import CACHE_COLLECTION, CACHE_THRESHOLD, DENSE_SIZE
from src.db import client
from src.embeddings import embed_dense


def init_cache() -> None:
    if not client.collection_exists(CACHE_COLLECTION):
        client.create_collection(
            CACHE_COLLECTION,
            vectors_config=models.VectorParams(
                size=DENSE_SIZE,
                distance=models.Distance.COSINE,
            ),
        )


def lookup(question: str) -> dict | None:
    init_cache()

    result = client.query_points(
        CACHE_COLLECTION,
        query=embed_dense(question),
        limit=1,
        with_payload=True,
    )

    if not result.points or result.points[0].score < CACHE_THRESHOLD:
        return None

    best = result.points[0]

    return {
        **best.payload["result"],
        "cached": True,
        "similarity": best.score,
    }


def store(question: str, result: dict) -> None:
    init_cache()

    point = models.PointStruct(
        id=str(uuid.uuid4()),
        vector=embed_dense(question),
        payload={
            "question": question,
            "result": result,
            "created_at": time.time(),
        },
    )

    client.upsert(CACHE_COLLECTION, [point])


def clear() -> None:
    if client.collection_exists(CACHE_COLLECTION):
        client.delete_collection(CACHE_COLLECTION)

    init_cache()
