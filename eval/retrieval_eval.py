import json
from pathlib import Path

from src.config import RETRIEVE_K
from src.reranker import rerank
from src.retriever import search

QUESTIONS_FILE = Path(__file__).parent / "questions.json"
K = 5


def is_match(hit: dict, item: dict) -> bool:
    if hit["paper"] != f"{item['paper_id']}.pdf":
        return False
    return any(b["page"] in item["pages"] for b in hit["blocks"])


def run_search(question: str, mode: str) -> list[dict]:
    if mode == "hybrid+rerank":
        candidates = search(question, "hybrid", limit=RETRIEVE_K)
        return rerank(question, candidates, top_k=K)
    return search(question, mode, limit=K)


def evaluate(mode: str, questions: list[dict]) -> tuple[float, float]:
    hits = 0
    reciprocal_ranks = 0.0

    for item in questions:
        for rank, hit in enumerate(run_search(item["question"], mode), start=1):
            if is_match(hit, item):
                hits += 1
                reciprocal_ranks += 1 / rank
                break

    n = len(questions)
    return hits / n, reciprocal_ranks / n


if __name__ == "__main__":
    questions = json.loads(QUESTIONS_FILE.read_text())
    for mode in ("dense", "sparse", "hybrid", "hybrid+rerank"):
        hit_rate, mrr = evaluate(mode, questions)
        print(f"{mode:14s} hit@{K}: {hit_rate:.2f}  MRR: {mrr:.2f}")
