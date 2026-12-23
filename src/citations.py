import re

MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(text: str, hits: list[dict]) -> list[dict]:
    numbers = set()
    for group in MARKER.findall(text):
        numbers.update(int(n) for n in group.split(","))

    citations = []
    for n in sorted(numbers):
        if 1 <= n <= len(hits):
            hit = hits[n - 1]
            citations.append(
                {
                    "number": n,
                    "paper": hit["paper"],
                    "page": hit["page"],
                    "blocks": hit["blocks"],
                    "text": hit["text"],
                }
            )
    return citations
