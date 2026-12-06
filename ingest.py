"""PDF ingestion: text extraction with page numbers and best-effort section detection."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf

# Common section headings in research papers (optionally numbered: "3", "3.1", "III.")
_SECTION_NAMES = (
    "abstract|introduction|background|related work|literature review|preliminaries|"
    "method|methods|methodology|proposed method|proposed approach|approach|system design|"
    "architecture|model|experimental setup|experiments|experimental results|implementation|"
    "dataset|datasets|data|evaluation|results|results and discussion|discussion|analysis|"
    "limitations|future work|conclusion|conclusions|conclusion and future work|references|acknowledg(e)?ments?"
)
_HEADING_RE = re.compile(
    rf"^\s*((\d+(\.\d+)*|[IVX]+)[\.\)]?\s+)?({_SECTION_NAMES})\s*:?\s*$",
    re.IGNORECASE,
)


@dataclass
class Page:
    doc_id: str
    doc_name: str
    page: int  # 1-based
    text: str
    section: str  # section active at the start of the page


@dataclass
class Document:
    doc_id: str
    doc_name: str
    title: str
    num_pages: int
    pages: list[Page]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _clean(text: str) -> str:
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_heading(line: str) -> str | None:
    if len(line) > 60:
        return None
    m = _HEADING_RE.match(line)
    if m:
        return m.group(4).strip().title()
    return None


def file_id(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


def load_pdf(path_or_bytes: str | Path | bytes, name: str | None = None) -> Document:
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        data = path.read_bytes()
        name = name or path.name
    else:
        data = path_or_bytes
        name = name or "uploaded.pdf"

    doc_id = file_id(data)
    pdf = pymupdf.open(stream=data, filetype="pdf")

    title = (pdf.metadata or {}).get("title") or ""
    pages: list[Page] = []
    current_section = "Front Matter"
    for i, pg in enumerate(pdf):
        raw = pg.get_text("text", sort=True)
        section_at_start = current_section
        for line in raw.splitlines():
            h = detect_heading(line)
            if h:
                current_section = h
        text = _clean(raw)
        if text:
            pages.append(Page(doc_id, name, i + 1, text, section_at_start))

    if not title.strip() and pages:
        # first reasonably long line on page 1 is usually the title
        for line in pages[0].text.splitlines():
            if 15 <= len(line.strip()) <= 200:
                title = line.strip()
                break
    num_pages = pdf.page_count
    pdf.close()
    if not pages:
        raise ValueError(
            f"No extractable text in {name}. It may be a scanned PDF; run OCR (e.g. ocrmypdf) first."
        )
    return Document(doc_id, name, title or name, num_pages, pages)
