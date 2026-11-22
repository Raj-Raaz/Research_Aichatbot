import os

from dotenv import load_dotenv
from groq import Groq

from src.cache import lookup, store
from src.citations import extract_citations
from src.config import FINAL_K, LLM_MODEL, RETRIEVE_K, USE_RERANKER
from src.reranker import rerank
from src.retriever import search

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

NOT_FOUND = "I could not find this in the papers."

SYSTEM_PROMPT = (
    "You answer questions about research papers using only the numbered sources provided. "
    "Cite every claim with its source number in square brackets, like [1] or [2][3]. "
    "Use only that format and never any other citation style. "
    "Write in plain text and avoid LaTeX or special math notation. "
    f"If the sources do not contain the answer, reply exactly: {NOT_FOUND}"
)


def retrieve_context(question: str, use_reranker: bool = USE_RERANKER) -> list[dict]:
    candidates = search(question, "hybrid", limit=RETRIEVE_K)
    if use_reranker:
        return rerank(question, candidates, top_k=FINAL_K)
    return candidates[:FINAL_K]


def build_prompt(question: str, hits: list[dict]) -> str:
    sources = "\n\n".join(
        f"[{i}] ({h['paper']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def answer(
    question: str, use_cache: bool = True, use_reranker: bool = USE_RERANKER
) -> dict:
    if use_cache:
        cached = lookup(question)
        if cached:
            return cached

    hits = retrieve_context(question, use_reranker)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
        temperature=0,
    )
    text = response.choices[0].message.content
    result = {
        "answer": text,
        "citations": extract_citations(text, hits),
        "contexts": [h["text"] for h in hits],
        "cached": False,
    }

    if use_cache and (result["citations"] or text.strip() == NOT_FOUND):
        store(question, result)
    return result


if __name__ == "__main__":
    import sys
    import time

    start = time.perf_counter()
    result = answer(sys.argv[1])
    elapsed = time.perf_counter() - start

    print(result["answer"], "\n")
    for c in result["citations"]:
        print(f"[{c['number']}] {c['paper']} p.{c['page']}")

    source = f"cache (similarity {result['similarity']:.2f})" if result["cached"] else "fresh"
    print(f"\n{source} | {elapsed:.2f}s")