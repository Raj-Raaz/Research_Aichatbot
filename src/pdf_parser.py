import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src.config import PAGE_MARGIN, PAPERS_DIR


@dataclass
class Block:
    page: int
    bbox: tuple[float, float, float, float]
    text: str


def extract_blocks(pdf_path: Path) -> list[Block]:
    blocks = []

    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            page_blocks = _read_page(page, page_num)
            blocks.extend(_sort_columns(page_blocks, page.rect.width))

    return blocks


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", " ".join(text.split()))
    return re.sub(r"([a-z])- ([a-z])", r"\1\2", text)


def _read_page(page: pymupdf.Page, page_num: int) -> list[Block]:
    width, height = page.rect.width, page.rect.height
    blocks = []

    for x0, y0, x1, y1, text, _, block_type in page.get_text("blocks"):
        if block_type != 0:
            continue
        if x1 < PAGE_MARGIN or x0 > width - PAGE_MARGIN:
            continue
        if y1 < PAGE_MARGIN or y0 > height - PAGE_MARGIN:
            continue

        text = clean_text(text)
        if text:
            blocks.append(Block(page_num, (x0, y0, x1, y1), text))

    return blocks


def _sort_columns(blocks: list[Block], page_width: float) -> list[Block]:
    mid = page_width / 2
    ordered, left, right = [], [], []

    for block in sorted(blocks, key=lambda b: b.bbox[1]):
        x0, _, x1, _ = block.bbox
        if x0 < mid < x1:
            ordered += left + right + [block]
            left, right = [], []
        elif x1 <= mid:
            left.append(block)
        else:
            right.append(block)

    return ordered + left + right


if __name__ == "__main__":
    import sys

    page = int(sys.argv[2])
    for b in extract_blocks(PAPERS_DIR / sys.argv[1]):
        if b.page == page:
            print(b.text[:80])
