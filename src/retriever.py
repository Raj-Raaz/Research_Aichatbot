from qdrant_client import models

from src.config import COLLECTION
from src.db import client
from src.embeddings import embed_query


def search(question: str, mode: str = "hybrid", limit: int = 20) -> list[dict]:
    vec = embed_query(question)

    if mode == "dense":
        result = client.query_points(
            COLLECTION,
            query=vec["dense"],
            using="dense",
            limit=limit,
            with_payload=True,
        )
    elif mode == "sparse":
        result = client.query_points(
            COLLECTION,
            query=vec["sparse"],
            using="sparse",
            limit=limit,
            with_payload=True,
        )
    else:
        result = client.query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(query=vec["dense"], using="dense", limit=limit * 2),
                models.Prefetch(query=vec["sparse"], using="sparse", limit=limit * 2),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

    return [{"score": p.score, **p.payload} for p in result.points]


if __name__ == "__main__":
    import sys

    question = sys.argv[1]
    for mode in ("dense", "sparse", "hybrid"):
        print(f"\n--- {mode} ---")
        for hit in search(question, mode, limit=5):
            print(f"{hit['paper']} p.{hit['page']} | {hit['text'][:90]}")
