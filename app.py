import time

import streamlit as st

from src.config import PAPERS_DIR
from src.generator import answer
from src.highlight import render_page

st.set_page_config(page_title="Research Paper Assistant", layout="wide")
st.title("Research Paper Assistant")

question = st.text_input("Ask a question about the papers")

if question:
    start = time.perf_counter()
    with st.spinner("Searching the papers..."):
        result = answer(question)
    elapsed = time.perf_counter() - start

    st.markdown(result["answer"])

    if result["cached"]:
        st.caption(f"Served from cache (similarity {result['similarity']:.2f}) in {elapsed:.2f}s")
    else:
        st.caption(f"Generated in {elapsed:.2f}s")

    for c in result["citations"]:
        with st.expander(f"[{c['number']}] {c['paper']}, page {c['page']}"):
            st.write(c["text"])
            for page in sorted({b["page"] for b in c["blocks"]}):
                boxes = [b["bbox"] for b in c["blocks"] if b["page"] == page]
                st.image(render_page(PAPERS_DIR / c["paper"], page, boxes))