from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.config import RERANK_MODEL

_model = TextCrossEncoder(RERANK_MODEL)


def rerank(question: str, hits: list[dict], top_k: int = 5) -> list[dict]:
    scores = list(_model.rerank(question, [h["text"] for h in hits]))
    ranked = sorted(zip(scores, hits), key=lambda pair: pair[0], reverse=True)
    return [{**hit, "rerank_score": float(score)} for score, hit in ranked[:top_k]]
