import re
from dataclasses import dataclass
from pathlib import Path

from src.config import CHUNK_MAX_CHARS, MIN_BLOCK_WORDS, PAPERS_DIR
from src.pdf_parser import Block, extract_blocks

REFERENCES_HEADING = re.compile(r"^(\d+\.?\s*)?references$", re.IGNORECASE)


@dataclass
class Chunk:
    paper: str
    text: str
    blocks: list[Block]


def chunk_paper(pdf_path: Path) -> list[Chunk]:
    blocks = _drop_references(extract_blocks(pdf_path))
    blocks = [b for b in blocks if len(b.text.split()) >= MIN_BLOCK_WORDS]

    chunks = []
    current: list[Block] = []
    length = 0

    for block in blocks:
        if current and length + len(block.text) > CHUNK_MAX_CHARS:
            chunks.append(_make_chunk(pdf_path.name, current))
            current, length = [], 0

        current.append(block)
        length += len(block.text)

    if current:
        chunks.append(_make_chunk(pdf_path.name, current))

    return chunks


def _drop_references(blocks: list[Block]) -> list[Block]:
    for i, block in enumerate(blocks):
        if REFERENCES_HEADING.match(block.text.strip()):
            return blocks[:i]
    return blocks


def _make_chunk(paper: str, blocks: list[Block]) -> Chunk:
    return Chunk(paper, " ".join(b.text for b in blocks), blocks)


if __name__ == "__main__":
    import sys

    chunks = chunk_paper(PAPERS_DIR / sys.argv[1])
    print(f"{len(chunks)} chunks")
    for c in chunks[:3]:
        print(f"page {c.blocks[0].page} | {len(c.text)} chars | {c.text[:150]}")
