"""Evaluation harness - answers the project card's open question:
which embedding model / retrieval strategy / vector DB / LLM gives the best trade-off?

Benchmark format (JSON list), see eval/benchmark.example.json:
  {"question": "...", "doc": "paper.pdf", "expected_pages": [3, 4],
   "keywords": ["ImageNet", "ResNet-50"]}            # keywords optional

Metrics
  Retrieval : Hit@k (any chunk from an expected page in top-k), MRR, retrieval latency
  Generation: keyword recall, citation coverage (share of sentences with [S#]),
              citation precision (cited sources that are on expected pages),
              faithfulness (LLM-as-judge, 1-5, optional --judge), generation latency

Usage
  python -m eval.evaluate --papers data/papers --bench eval/benchmark.json --retrieval-only \
      --embeddings sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 \
      --modes similarity mmr --top-k 4 6 --stores faiss chroma
  python -m eval.evaluate --papers data/papers --bench eval/benchmark.json --llm gemini --judge
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from researchrag.config import Config  # noqa: E402
from researchrag.rag import ResearchRAG, format_context  # noqa: E402

JUDGE = """You are grading whether an ANSWER is faithful to the SOURCES.
Score 1-5: 5 = every claim is supported by the sources; 3 = mostly supported with minor unsupported details;
1 = largely unsupported or contradicts the sources. Reply with only the integer.

SOURCES:
{context}

QUESTION: {question}
ANSWER: {answer}"""


def build_engine(cfg: Config, papers: Path) -> ResearchRAG:
    rag = ResearchRAG(cfg)
    for pdf in sorted(papers.glob("*.pdf")):
        rag.add_pdf(pdf)
    return rag


def run_config(cfg: Config, papers: Path, bench: list[dict], retrieval_only: bool, judge: bool) -> dict:
    rag = build_engine(cfg, papers)
    name_to_id = {d["doc_name"]: d["doc_id"] for d in rag.docs.values()}
    rows = []
    for item in bench:
        doc_ids = [name_to_id[item["doc"]]] if item.get("doc") in name_to_id else None
        exp = set(item.get("expected_pages", []))
        t0 = time.perf_counter()
        srcs = rag.retrieve(item["question"], cfg.top_k, doc_ids)
        r_lat = time.perf_counter() - t0
        ranks = [i + 1 for i, s in enumerate(srcs) if s.chunk.page in exp]
        row = {
            "question": item["question"],
            "hit": 1.0 if ranks else 0.0,
            "rr": 1.0 / ranks[0] if ranks else 0.0,
            "retrieval_s": r_lat,
        }
        if not retrieval_only:
            ans = rag.ask(item["question"], doc_ids)
            kws = item.get("keywords", [])
            row["keyword_recall"] = (sum(k.lower() in ans.text.lower() for k in kws) / len(kws)) if kws else None
            row["citation_coverage"] = ans.citation_coverage
            cited = ans.cited_sources
            row["citation_precision"] = (sum(s.chunk.page in exp for s in cited) / len(cited)) if cited else 0.0
            row["generation_s"] = ans.timings.get("generation_s", 0)
            if judge:
                out = rag.llm.generate(JUDGE.format(context=format_context(ans.sources, 1200),
                                                    question=item["question"], answer=ans.text))
                m = re.search(r"[1-5]", out)
                row["faithfulness"] = int(m.group(0)) if m else None
            row["answer"] = ans.text
        rows.append(row)

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(st.mean(vals), 4) if vals else None

    summary = {
        "embedding": cfg.embedding_model, "store": cfg.vector_store, "mode": cfg.retrieval_mode, "top_k": cfg.top_k,
        "llm": None if retrieval_only else f"{cfg.llm_provider}:{rag.llm.model}",
        f"hit@k": mean("hit"), "mrr": mean("rr"), "retrieval_s": mean("retrieval_s"),
    }
    if not retrieval_only:
        summary |= {k: mean(k) for k in ("keyword_recall", "citation_coverage", "citation_precision", "faithfulness", "generation_s")}
    return {"summary": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--embeddings", nargs="+", default=[Config().embedding_model])
    ap.add_argument("--stores", nargs="+", default=["faiss"])
    ap.add_argument("--modes", nargs="+", default=["mmr"])
    ap.add_argument("--top-k", nargs="+", type=int, default=[6])
    ap.add_argument("--chunk-sizes", nargs="+", type=int, default=[1000])
    ap.add_argument("--llm", default=Config().llm_provider)
    ap.add_argument("--llm-model", default="")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge faithfulness score")
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    a = ap.parse_args()

    bench = json.loads(a.bench.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for emb, store, mode, k, cs in itertools.product(a.embeddings, a.stores, a.modes, a.top_k, a.chunk_sizes):
        with tempfile.TemporaryDirectory() as tmp:  # fresh index per configuration
            cfg = Config(data_dir=Path(tmp), embedding_model=emb, vector_store=store, retrieval_mode=mode,
                         top_k=k, chunk_size=cs, llm_provider=a.llm, llm_model=a.llm_model)
            print(f"-> {emb} | {store} | {mode} | k={k} | chunk={cs}", flush=True)
            res = run_config(cfg, a.papers, bench, a.retrieval_only, a.judge)
        res["summary"]["chunk_size"] = cs
        summaries.append(res["summary"])
        tag = f"{emb.replace('/', '_')}_{store}_{mode}_k{k}_c{cs}"
        (a.out / f"{tag}.json").write_text(json.dumps(res, indent=2))
        print("   ", res["summary"], flush=True)

    keys = list(dict.fromkeys(k for s in summaries for k in s))
    with open(a.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)
    best = max(summaries, key=lambda s: (s["mrr"] or 0, s["hit@k"] or 0))
    print(f"\nBest by MRR: {best}\nResults written to {a.out}/summary.csv")


if __name__ == "__main__":
    main()
