"""Vector store backends (FAISS, ChromaDB) behind one interface, plus MMR re-ranking."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk


class BaseStore:
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, qvec: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float, np.ndarray]]: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def chunks_for_doc(self, doc_id: str) -> list[Chunk]: ...
    def save(self) -> None: ...


class FaissStore(BaseStore):
    """Exact inner-product FAISS index. Rebuilt on delete (fine for tens of papers)."""

    def __init__(self, path: Path, dim: int):
        import faiss

        self.faiss = faiss
        self.path = path
        self.dim = dim
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.index = faiss.IndexFlatIP(dim)
        if (path / "chunks.json").exists():
            self._load()

    def _load(self):
        self.chunks = [Chunk(**c) for c in json.loads((self.path / "chunks.json").read_text())]
        self.vectors = np.load(self.path / "vectors.npy")
        if self.vectors.shape[1] != self.dim:
            raise ValueError("Saved index dimension does not match the embedding model.")
        self.index = self.faiss.IndexFlatIP(self.dim)
        if len(self.vectors):
            self.index.add(self.vectors)

    def save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks]))
        np.save(self.path / "vectors.npy", self.vectors)

    def add(self, chunks, vectors):
        if not chunks:
            return
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        self.index.add(vectors.astype(np.float32))

    def search(self, qvec, k, doc_ids=None):
        if not self.chunks:
            return []
        if doc_ids:
            # filtered exact search over the subset
            idx = [i for i, c in enumerate(self.chunks) if c.doc_id in doc_ids]
            if not idx:
                return []
            sub = self.vectors[idx]
            scores = sub @ qvec
            order = np.argsort(-scores)[:k]
            return [(self.chunks[idx[o]], float(scores[o]), sub[o]) for o in order]
        scores, ids = self.index.search(qvec.reshape(1, -1).astype(np.float32), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s), self.vectors[i]) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def delete_doc(self, doc_id):
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), np.float32)
        self.index = self.faiss.IndexFlatIP(self.dim)
        if len(self.vectors):
            self.index.add(self.vectors)

    def chunks_for_doc(self, doc_id):
        return [c for c in self.chunks if c.doc_id == doc_id]


class ChromaStore(BaseStore):
    def __init__(self, path: Path, dim: int):
        import chromadb

        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.col = self.client.get_or_create_collection("papers", metadata={"hnsw:space": "ip"})

    def add(self, chunks, vectors):
        if not chunks:
            return
        self.col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "doc_name": c.doc_name, "page": c.page, "section": c.section} for c in chunks],
        )

    def _to_chunk(self, cid, doc, meta):
        return Chunk(cid, meta["doc_id"], meta["doc_name"], int(meta["page"]), meta["section"], doc)

    def search(self, qvec, k, doc_ids=None):
        n = self.col.count()
        if n == 0:
            return []
        where = {"doc_id": {"$in": list(doc_ids)}} if doc_ids else None
        r = self.col.query(
            query_embeddings=[qvec.tolist()],
            n_results=min(k, n),
            where=where,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        out = []
        for cid, doc, meta, dist, emb in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0], r["embeddings"][0]):
            out.append((self._to_chunk(cid, doc, meta), 1.0 - float(dist), np.asarray(emb, dtype=np.float32)))
        return out

    def delete_doc(self, doc_id):
        self.col.delete(where={"doc_id": doc_id})

    def chunks_for_doc(self, doc_id):
        r = self.col.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        chunks = [self._to_chunk(i, d, m) for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
        return sorted(chunks, key=lambda c: (c.page, int(c.chunk_id.rsplit("-c", 1)[1])))

    def save(self):
        pass  # persistent client writes automatically


def make_store(kind: str, path: Path, dim: int) -> BaseStore:
    if kind == "faiss":
        return FaissStore(path, dim)
    if kind == "chroma":
        return ChromaStore(path, dim)
    raise ValueError(f"Unknown vector store: {kind}")


def mmr(qvec: np.ndarray, candidates: list[tuple[Chunk, float, np.ndarray]], k: int, lam: float = 0.6):
    """Maximal Marginal Relevance: balance relevance to the query with diversity among results."""
    if len(candidates) <= k:
        return candidates
    vecs = np.vstack([c[2] for c in candidates])
    rel = vecs @ qvec
    selected: list[int] = []
    remaining = list(range(len(candidates)))
    while remaining and len(selected) < k:
        if not selected:
            best = remaining[int(np.argmax(rel[remaining]))]
        else:
            sim_to_sel = vecs[remaining] @ vecs[selected].T
            scores = lam * rel[remaining] - (1 - lam) * sim_to_sel.max(axis=1)
            best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected]
