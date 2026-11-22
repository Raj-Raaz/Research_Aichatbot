from pathlib import Path

import pymupdf


def render_page(pdf_path: Path, page_num: int, bboxes: list[list[float]]) -> bytes:
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_num - 1]
        for bbox in bboxes:
            page.draw_rect(
                pymupdf.Rect(bbox), color=None, fill=(1, 0.85, 0), fill_opacity=0.35
            )
        return page.get_pixmap(dpi=100).tobytes("png")