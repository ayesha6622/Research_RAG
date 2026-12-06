"""Split pages into overlapping chunks while keeping document, page and section metadata."""
from __future__ import annotations

from dataclasses import dataclass, asdict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .ingest import Document, detect_heading


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    def citation(self) -> str:
        return f"{self.doc_name}, p.{self.page} ({self.section})"


def chunk_document(doc: Document, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page in doc.pages:
        section = page.section
        for j, piece in enumerate(splitter.split_text(page.text)):
            # update section if a heading appears inside this piece (first one wins for the chunk)
            for line in piece.splitlines()[:3]:
                h = detect_heading(line)
                if h:
                    section = h
                    break
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-p{page.page}-c{j}",
                    doc_id=doc.doc_id,
                    doc_name=doc.doc_name,
                    page=page.page,
                    section=section,
                    text=piece,
                )
            )
            # carry forward the last heading seen anywhere in the piece
            for line in piece.splitlines():
                h = detect_heading(line)
                if h:
                    section = h
    return chunks
