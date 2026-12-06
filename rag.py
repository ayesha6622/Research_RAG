"""The ResearchRAG engine: ingest -> retrieve -> generate grounded, cited output."""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import prompts
from .chunking import Chunk, chunk_document
from .config import Config
from .embeddings import get_embedder
from .ingest import load_pdf
from .llm import LLM, extract_json
from .vectorstore import make_store, mmr


@dataclass
class Source:
    tag: str  # "S1"
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {"tag": self.tag, "score": round(self.score, 4), **self.chunk.to_dict()}


@dataclass
class Answer:
    text: str
    sources: list[Source]
    cited_tags: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def cited_sources(self) -> list[Source]:
        return [s for s in self.sources if s.tag in self.cited_tags]

    @property
    def citation_coverage(self) -> float:
        """Share of answer sentences that carry at least one [S#] tag (a simple explainability signal)."""
        sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", self.text) if len(s.strip()) > 20]
        if not sents:
            return 0.0
        return sum(bool(re.search(r"\[S\d+\]", s)) for s in sents) / len(sents)


def _cited(text: str) -> list[str]:
    return sorted(set(re.findall(r"\[(S\d+)\]", text.replace("][", "] ["))), key=lambda t: int(t[1:]))


def format_context(sources: list[Source], max_chars: int = 1800) -> str:
    return "\n".join(
        f"[{s.tag}] {s.chunk.doc_name} | page {s.chunk.page} | {s.chunk.section}\n{s.chunk.text[:max_chars]}"
        for s in sources
    )


class ResearchRAG:
    def __init__(self, cfg: Config | None = None, llm: LLM | None = None):
        self.cfg = cfg or Config()
        self.embedder = get_embedder(self.cfg.embedding_model)
        self.store = make_store(self.cfg.vector_store, self.cfg.index_dir, self.embedder.dim)
        self._llm = llm
        self.registry_path = self.cfg.index_dir / "documents.json"
        self.docs: dict[str, dict] = (
            json.loads(self.registry_path.read_text()) if self.registry_path.exists() else {}
        )

    # ------------------------------------------------------------------ setup
    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = LLM(self.cfg.llm_provider, self.cfg.llm_model, self.cfg.temperature)
        return self._llm

    def _save(self):
        self.store.save()
        self.cfg.index_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(self.docs, indent=2))

    # -------------------------------------------------------------- ingestion
    def add_pdf(self, path_or_bytes, name: str | None = None) -> dict:
        t0 = time.perf_counter()
        doc = load_pdf(path_or_bytes, name)
        if doc.doc_id in self.docs:
            return self.docs[doc.doc_id] | {"status": "already indexed"}
        chunks = chunk_document(doc, self.cfg.chunk_size, self.cfg.chunk_overlap)
        vecs = self.embedder.embed_documents([c.text for c in chunks])
        self.store.add(chunks, vecs)
        self.docs[doc.doc_id] = {
            "doc_id": doc.doc_id,
            "doc_name": doc.doc_name,
            "title": doc.title,
            "num_pages": doc.num_pages,
            "num_chunks": len(chunks),
        }
        self._save()
        return self.docs[doc.doc_id] | {"status": "indexed", "seconds": round(time.perf_counter() - t0, 2)}

    def remove(self, doc_id: str):
        self.store.delete_doc(doc_id)
        self.docs.pop(doc_id, None)
        self._save()

    def doc_name(self, doc_id: str) -> str:
        return self.docs[doc_id]["doc_name"]

    # -------------------------------------------------------------- retrieval
    def retrieve(self, query: str, k: int | None = None, doc_ids: list[str] | None = None,
                 mode: str | None = None, start_tag: int = 1) -> list[Source]:
        k = k or self.cfg.top_k
        mode = mode or self.cfg.retrieval_mode
        q = self.embedder.embed_query(query)
        if mode == "mmr":
            cands = self.store.search(q, max(self.cfg.fetch_k, k), doc_ids)
            hits = mmr(q, cands, k, self.cfg.mmr_lambda)
        else:
            hits = self.store.search(q, k, doc_ids)
        return [Source(f"S{start_tag + i}", c, s) for i, (c, s, _) in enumerate(hits)]

    # ----------------------------------------------------------------- tasks
    def ask(self, question: str, doc_ids: list[str] | None = None, k: int | None = None) -> Answer:
        t0 = time.perf_counter()
        # Balanced retrieval when several papers are selected, so one paper doesn't dominate
        if doc_ids and len(doc_ids) > 1:
            per = max(2, (k or self.cfg.top_k) // len(doc_ids))
            sources: list[Source] = []
            for d in doc_ids:
                sources += self.retrieve(question, per, [d], start_tag=len(sources) + 1)
        else:
            sources = self.retrieve(question, k, doc_ids)
        t1 = time.perf_counter()
        if not sources:
            return Answer("No indexed papers to search. Upload a PDF first.", [], [], {})
        text = self.llm.generate(prompts.QA.format(context=format_context(sources), question=question), prompts.SYSTEM)
        t2 = time.perf_counter()
        return Answer(text, sources, _cited(text), {"retrieval_s": round(t1 - t0, 3), "generation_s": round(t2 - t1, 3)})

    def summarize(self, doc_id: str, per_field_k: int = 3) -> dict:
        """Structured summary: retrieve evidence per field, then one extraction call."""
        sources: list[Source] = []
        seen: set[str] = set()
        for fld in prompts.SUMMARY_FIELDS:
            for s in self.retrieve(prompts.SUMMARY_QUERIES[fld], per_field_k, [doc_id], mode="similarity"):
                if s.chunk.chunk_id not in seen:
                    seen.add(s.chunk.chunk_id)
                    sources.append(s)
        # always include the opening of the paper (title/abstract)
        first = [c for c in self.store.chunks_for_doc(doc_id) if c.page == 1][:1]
        for c in first:
            if c.chunk_id not in seen:
                sources.insert(0, Source("S0", c, 1.0))
        for i, s in enumerate(sources):
            s.tag = f"S{i + 1}"
        prompt = prompts.EXTRACT.format(
            context=format_context(sources, 1200),
            doc_name=self.doc_name(doc_id),
            keys=", ".join(prompts.SUMMARY_FIELDS),
        )
        raw = self.llm.generate(prompt, prompts.SYSTEM)
        try:
            fields = extract_json(raw)
        except Exception:
            fields = {f: raw if f == "problem" else "Could not parse model output." for f in prompts.SUMMARY_FIELDS}
        return {"doc_id": doc_id, "doc_name": self.doc_name(doc_id), "fields": fields, "sources": sources}

    def compare(self, doc_ids: list[str], aspects: list[str] | None = None) -> dict:
        """Side-by-side comparison. Each paper is summarised independently (in parallel), then aligned."""
        aspects = aspects or prompts.SUMMARY_FIELDS
        with ThreadPoolExecutor(max_workers=min(4, len(doc_ids))) as ex:
            summaries = list(ex.map(self.summarize, doc_ids))
        table = {a: {s["doc_name"]: s["fields"].get(a, "Not stated in the retrieved text.") for s in summaries} for a in aspects}
        return {"table": table, "summaries": summaries}

    def research_gaps(self, doc_ids: list[str] | None = None) -> Answer:
        doc_ids = doc_ids or list(self.docs)
        sources: list[Source] = []
        for q in ("limitations and weaknesses of the approach", "future work and open problems",
                  "assumptions, constraints, and settings not evaluated"):
            for d in doc_ids:
                for s in self.retrieve(q, 2, [d], mode="similarity"):
                    if all(s.chunk.chunk_id != x.chunk.chunk_id for x in sources):
                        sources.append(s)
        for i, s in enumerate(sources):
            s.tag = f"S{i + 1}"
        papers = ", ".join(self.doc_name(d) for d in doc_ids)
        text = self.llm.generate(prompts.GAPS.format(context=format_context(sources, 1200), papers=papers), prompts.SYSTEM)
        return Answer(text, sources, _cited(text))


def strip_tags_to_pages(text: str, sources: list[Source]) -> str:
    """Replace [S#] tags with human-readable (doc, p.N) references, e.g. for exports."""
    lookup = {s.tag: f"({s.chunk.doc_name}, p.{s.chunk.page})" for s in sources}
    return re.sub(r"\[(S\d+)\]", lambda m: lookup.get(m.group(1), m.group(0)), text)
