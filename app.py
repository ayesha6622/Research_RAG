"""Streamlit interface for ResearchRAG.  Run:  streamlit run app.py"""
from __future__ import annotations

import io
import re

import pandas as pd
import streamlit as st

from researchrag.config import Config, DEFAULT_LLM_MODELS
from researchrag.prompts import SUMMARY_FIELDS
from researchrag.rag import ResearchRAG, strip_tags_to_pages

st.set_page_config(page_title="ResearchRAG", layout="wide")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("ResearchRAG")
    st.caption("Explainable RAG for research-paper analysis")

    with st.expander("Settings", expanded=False):
        base = Config()
        provider = st.selectbox("LLM provider", ["gemini", "groq", "ollama"],
                                index=["gemini", "groq", "ollama"].index(base.llm_provider) if base.llm_provider in ("gemini", "groq", "ollama") else 0)
        model = st.text_input("LLM model", value=base.llm_model or DEFAULT_LLM_MODELS[provider])
        emb_options = list(dict.fromkeys([
            base.embedding_model,
            "sentence-transformers/all-MiniLM-L6-v2",
            "BAAI/bge-small-en-v1.5",
            "intfloat/e5-base-v2",
            "sentence-transformers/all-mpnet-base-v2",
        ]))
        emb = st.selectbox("Embedding model", emb_options, index=0)
        store = st.selectbox("Vector store", ["faiss", "chroma"], index=0 if base.vector_store == "faiss" else 1)
        mode = st.radio("Retrieval", ["mmr", "similarity"], horizontal=True)
        top_k = st.slider("Top-k chunks", 2, 15, base.top_k)

    cfg = Config(llm_provider=provider, llm_model=model, embedding_model=emb,
                 vector_store=store, retrieval_mode=mode, top_k=top_k)


@st.cache_resource(show_spinner="Loading embedding model and index...")
def get_engine(provider, model, emb, store, mode, top_k):
    return ResearchRAG(Config(llm_provider=provider, llm_model=model, embedding_model=emb,
                              vector_store=store, retrieval_mode=mode, top_k=top_k))


try:
    rag = get_engine(provider, model, emb, store, mode, top_k)
except Exception as e:
    st.error(f"Could not start engine: {e}")
    st.stop()

with st.sidebar:
    st.subheader("Papers")
    files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
    if files and st.button("Index uploaded papers", type="primary"):
        for f in files:
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    info = rag.add_pdf(f.getvalue(), f.name)
                    st.success(f"{f.name}: {info['status']} ({info['num_chunks']} chunks)")
                except Exception as e:
                    st.error(f"{f.name}: {e}")

    for d in list(rag.docs.values()):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['doc_name']}**  \n{d['num_pages']} pages, {d['num_chunks']} chunks")
        if c2.button("x", key=f"rm-{d['doc_id']}", help="Remove from index"):
            rag.remove(d["doc_id"])
            st.rerun()

if not rag.docs:
    st.info("Upload one or more research-paper PDFs in the sidebar to begin.")
    st.stop()

name_to_id = {d["doc_name"]: d["doc_id"] for d in rag.docs.values()}


def render_sources(sources, cited_only=False, cited=None):
    shown = [s for s in sources if (not cited_only or s.tag in (cited or []))]
    for s in shown:
        mark = "cited" if cited and s.tag in cited else "retrieved"
        with st.expander(f"[{s.tag}] {s.chunk.doc_name} - p.{s.chunk.page} - {s.chunk.section}  (score {s.score:.3f}, {mark})"):
            st.text(s.chunk.text)


def highlight(text: str) -> str:
    return re.sub(r"\[(S\d+)\]", r"`\1`", text)


tab_qa, tab_sum, tab_cmp, tab_gap = st.tabs(["Ask", "Summarize", "Compare", "Research gaps"])

# ---------------------------------------------------------------------- Ask
with tab_qa:
    scope = st.multiselect("Search in", list(name_to_id), default=list(name_to_id))
    if "history" not in st.session_state:
        st.session_state.history = []
    for q, a in st.session_state.history:
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            st.markdown(highlight(a.text))
            st.caption(f"Citation coverage {a.citation_coverage:.0%} | retrieval {a.timings.get('retrieval_s', 0)}s | generation {a.timings.get('generation_s', 0)}s")
            render_sources(a.sources, cited=a.cited_tags)
    q = st.chat_input("e.g. What dataset was used? Compare the methodologies.")
    if q:
        with st.spinner("Retrieving and generating..."):
            try:
                a = rag.ask(q, [name_to_id[n] for n in scope] or None)
                st.session_state.history.append((q, a))
            except Exception as e:
                st.error(str(e))
        st.rerun()

# --------------------------------------------------------------- Summarize
with tab_sum:
    pick = st.selectbox("Paper", list(name_to_id), key="sum_pick")
    if st.button("Generate structured summary"):
        with st.spinner("Extracting..."):
            st.session_state.summary = rag.summarize(name_to_id[pick])
    s = st.session_state.get("summary")
    if s:
        st.subheader(s["doc_name"])
        for f in SUMMARY_FIELDS:
            st.markdown(f"**{f.replace('_', ' ').title()}**  \n{highlight(str(s['fields'].get(f, '')))}")
        md = "\n\n".join(f"## {f.replace('_',' ').title()}\n{strip_tags_to_pages(str(s['fields'].get(f,'')), s['sources'])}" for f in SUMMARY_FIELDS)
        st.download_button("Download summary (.md)", f"# {s['doc_name']}\n\n{md}", file_name=f"{s['doc_name']}_summary.md")
        st.markdown("**Evidence**")
        render_sources(s["sources"])

# ----------------------------------------------------------------- Compare
with tab_cmp:
    picks = st.multiselect("Papers to compare (2+)", list(name_to_id), default=list(name_to_id)[:2])
    aspects = st.multiselect("Aspects", SUMMARY_FIELDS, default=["problem", "dataset", "methodology", "results", "limitations"])
    if st.button("Compare", disabled=len(picks) < 2):
        with st.spinner("Analysing each paper and aligning results..."):
            st.session_state.cmp = rag.compare([name_to_id[p] for p in picks], aspects)
    c = st.session_state.get("cmp")
    if c:
        all_src = {s["doc_name"]: s["sources"] for s in c["summaries"]}
        rows = {a.replace("_", " ").title(): {p: strip_tags_to_pages(str(v), all_src[p]) for p, v in cols.items()} for a, cols in c["table"].items()}
        df = pd.DataFrame(rows).T
        st.dataframe(df, use_container_width=True)
        buf = io.StringIO()
        df.to_csv(buf)
        st.download_button("Download comparison (.csv)", buf.getvalue(), file_name="comparison.csv")

# ------------------------------------------------------------ Research gaps
with tab_gap:
    gp = st.multiselect("Papers", list(name_to_id), default=list(name_to_id), key="gap_pick")
    st.caption("Suggestions are research leads derived from stated limitations and future work, not authoritative conclusions.")
    if st.button("Find potential research gaps"):
        with st.spinner("Analysing limitations and future work..."):
            st.session_state.gaps = rag.research_gaps([name_to_id[p] for p in gp])
    g = st.session_state.get("gaps")
    if g:
        st.markdown(highlight(g.text))
        render_sources(g.sources, cited=g.cited_tags)
