"""Offline end-to-end tests (hash embedder + mock LLM; no network or API keys needed)."""
from pathlib import Path

import pytest

from researchrag.config import Config
from researchrag.ingest import load_pdf
from researchrag.chunking import chunk_document
from researchrag.llm import LLM
from researchrag.rag import ResearchRAG
from tests.make_sample_papers import build


@pytest.fixture(scope="module")
def papers(tmp_path_factory):
    return build(tmp_path_factory.mktemp("papers"))


@pytest.fixture(params=["faiss", "chroma"])
def rag(request, papers, tmp_path):
    cfg = Config(data_dir=tmp_path, embedding_model="hash", vector_store=request.param, llm_provider="mock", top_k=4)
    r = ResearchRAG(cfg, llm=LLM("mock"))
    for p in papers:
        r.add_pdf(p)
    return r


def test_ingest_keeps_pages_and_sections(papers):
    doc = load_pdf(papers[0])
    assert doc.num_pages == 3
    assert doc.title.startswith("Deep CNNs")
    chunks = chunk_document(doc, 400, 50)
    sections = {c.section for c in chunks}
    assert {"Dataset", "Methodology", "Results"} <= sections or "Dataset" in sections
    assert all(c.page >= 1 for c in chunks)


def test_retrieval_filters_by_doc(rag):
    ids = list(rag.docs)
    srcs = rag.retrieve("CheXpert dataset radiographs", 3, [ids[1]])
    assert srcs and all(s.chunk.doc_id == ids[1] for s in srcs)
    assert srcs[0].chunk.page == 2


def test_ask_returns_citations(rag):
    a = rag.ask("What dataset was used?")
    assert a.cited_tags and a.citation_coverage > 0
    assert all(s.chunk.page for s in a.cited_sources)


def test_multi_doc_balanced(rag):
    a = rag.ask("dataset", list(rag.docs), k=4)
    assert len({s.chunk.doc_id for s in a.sources}) == 2


def test_summary_and_compare(rag):
    ids = list(rag.docs)
    s = rag.summarize(ids[0])
    assert set(s["fields"]) >= {"problem", "dataset", "results"}
    c = rag.compare(ids, ["dataset", "results"])
    assert set(c["table"]) == {"dataset", "results"}
    assert len(c["table"]["dataset"]) == 2


def test_gaps_and_dedupe_and_remove(rag, papers):
    g = rag.research_gaps()
    assert g.sources
    assert rag.add_pdf(papers[0])["status"] == "already indexed"
    first = list(rag.docs)[0]
    rag.remove(first)
    assert first not in rag.docs
    assert not rag.retrieve("ResNet", 3, [first])


def test_index_persists(papers, tmp_path):
    cfg = Config(data_dir=tmp_path, embedding_model="hash", vector_store="faiss", llm_provider="mock")
    r1 = ResearchRAG(cfg, llm=LLM("mock"))
    r1.add_pdf(papers[0])
    r2 = ResearchRAG(cfg, llm=LLM("mock"))
    assert list(r2.docs) == list(r1.docs)
    assert r2.retrieve("dataset", 2)
