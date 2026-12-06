"""Central configuration. Values can be overridden through environment variables or a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Config:
    # Storage
    data_dir: Path = field(default_factory=lambda: Path(_env("RR_DATA_DIR", "data")))

    # Chunking
    chunk_size: int = int(_env("RR_CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(_env("RR_CHUNK_OVERLAP", "150"))

    # Embeddings: any sentence-transformers model name, or "hash" for an offline test embedder
    embedding_model: str = _env("RR_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Vector store: "faiss" or "chroma"
    vector_store: str = _env("RR_VECTOR_STORE", "faiss")

    # Retrieval
    top_k: int = int(_env("RR_TOP_K", "6"))
    retrieval_mode: str = _env("RR_RETRIEVAL_MODE", "mmr")  # "similarity" | "mmr"
    mmr_lambda: float = float(_env("RR_MMR_LAMBDA", "0.6"))
    fetch_k: int = int(_env("RR_FETCH_K", "20"))

    # LLM: "gemini" | "ollama" | "groq" | "mock"
    llm_provider: str = _env("RR_LLM_PROVIDER", "gemini")
    llm_model: str = _env("RR_LLM_MODEL", "")  # blank -> provider default
    temperature: float = float(_env("RR_TEMPERATURE", "0.1"))

    @property
    def index_dir(self) -> Path:
        safe = self.embedding_model.replace("/", "__")
        return self.data_dir / "index" / f"{self.vector_store}_{safe}"


DEFAULT_LLM_MODELS = {
    "gemini": "gemini-2.5-flash",
    "ollama": "mistral",
    "groq": "llama-3.1-8b-instant",
    "mock": "mock",
}
