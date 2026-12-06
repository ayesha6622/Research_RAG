# ResearchRAG: An Explainable RAG-Based Research Paper Analysis and Comparison System

Upload research papers (PDF), ask questions, and get answers **grounded in the papers with page-level citations**.
Also generates structured summaries, side-by-side comparisons, and evidence-backed research-gap suggestions.

```
PDF(s) -> Text extraction (PyMuPDF, page + section metadata) -> Chunking (LangChain splitter)
       -> Embeddings (Sentence Transformers) -> Vector DB (FAISS / ChromaDB)
       -> Retrieval (similarity or MMR, per-paper balanced) -> LLM (Gemini / Mistral / Llama)
       -> Grounded answer with [S#] citations -> source, page, section shown in UI
```

## Features
| Feature | Where |
|---|---|
| Multi-PDF upload, page and section metadata, duplicate detection | `researchrag/ingest.py` |
| Chunking with overlap, section carried per chunk | `researchrag/chunking.py` |
| Sentence-Transformers embeddings (MiniLM, BGE, E5 with correct prefixes) | `researchrag/embeddings.py` |
| FAISS or ChromaDB behind one interface, persistent, per-paper filtering, MMR | `researchrag/vectorstore.py` |
| Gemini, Ollama (Mistral / Llama local), Groq (Llama hosted) | `researchrag/llm.py` |
| Q&A, structured summary, comparison, research gaps | `researchrag/rag.py` |
| Explainability: every claim tagged `[S#]` -> doc, page, section, similarity score; citation-coverage metric | `rag.py`, `app.py` |
| Evaluation grid: Hit@k, MRR, keyword recall, citation precision/coverage, LLM-judge faithfulness, latency | `eval/evaluate.py` |
| Streamlit UI with downloads (summary .md, comparison .csv) | `app.py` |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # add GEMINI_API_KEY (free at aistudio.google.com)
streamlit run app.py
```
First run downloads the embedding model (~90 MB for MiniLM).

**Local LLM instead of Gemini:** install [Ollama](https://ollama.com), run `ollama pull mistral`, set `RR_LLM_PROVIDER=ollama`.
**Hosted Llama:** set `RR_LLM_PROVIDER=groq` and `GROQ_API_KEY`.

## Evaluation (answers the "one thing unsure about" in the project card)
1. Put papers in `data/papers/`.
2. Write a benchmark like `eval/benchmark.example.json`: question, paper file name, page(s) holding the answer, optional keywords. 20 to 40 questions across 3 to 5 papers is enough.
3. Compare retrieval configurations (no LLM calls, fast):
```bash
python -m eval.evaluate --papers data/papers --bench eval/benchmark.json --retrieval-only \
  --embeddings sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 intfloat/e5-base-v2 \
  --stores faiss chroma --modes similarity mmr --top-k 4 6 8 --chunk-sizes 600 1000
```
4. Run the best one end to end with answer-quality metrics:
```bash
python -m eval.evaluate --papers data/papers --bench eval/benchmark.json --llm gemini --judge
```
Results go to `eval/results/summary.csv` (one row per configuration) plus per-question JSON.

Try it on the bundled sample papers: `python tests/make_sample_papers.py` then use `eval/benchmark.example.json`.

## Tests
```bash
pytest -q     # offline: hash embedder + mock LLM, runs against both FAISS and Chroma
```

## Configuration (`.env`)
| Variable | Default | Notes |
|---|---|---|
| `RR_LLM_PROVIDER` | `gemini` | `gemini`, `ollama`, `groq`, `mock` |
| `RR_LLM_MODEL` | provider default | e.g. `gemini-2.5-flash`, `mistral`, `llama-3.1-8b-instant` |
| `RR_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | any sentence-transformers model |
| `RR_VECTOR_STORE` | `faiss` | `faiss` or `chroma` |
| `RR_RETRIEVAL_MODE` | `mmr` | `mmr` or `similarity` |
| `RR_TOP_K` / `RR_FETCH_K` / `RR_MMR_LAMBDA` | 6 / 20 / 0.6 | retrieval knobs |
| `RR_CHUNK_SIZE` / `RR_CHUNK_OVERLAP` | 1000 / 150 | characters |

## Design notes
- **Grounding:** the system prompt restricts the LLM to numbered sources and requires `[S#]` on every claim; the UI marks which retrieved chunks were actually cited.
- **Multi-paper fairness:** with several papers selected, retrieval runs per paper so one long paper cannot crowd out the others.
- **Comparison:** each paper is summarised independently (in parallel) with field-specific retrieval queries, then aligned into a table. This avoids the model mixing up which result belongs to which paper.
- **Research gaps** are built only from retrieved limitations and future-work passages and are labelled as leads, not conclusions.
- **Limitations:** scanned PDFs need OCR first (`ocrmypdf`); section detection is heuristic; tables and figures are read as plain text.

## Milestones (from the project card)
1. Document ingestion: done  2. RAG pipeline: done  3. Explainability: done  4. Paper analysis: done
5. Paper comparison: done  6. Evaluation: harness done, needs your benchmark  7. Streamlit app + docs: done
