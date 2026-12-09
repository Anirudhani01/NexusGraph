"""Heading-aware chunking.

Each chunk is a section (or a window of a long section) prefixed with the document title and
its headings, so a chunk is understandable and citable on its own. Long sections are split on
line boundaries into windows of at most `max_tokens` with `overlap` tokens carried over;
tiny sections are merged into a neighbour of the same document.
"""
from dataclasses import dataclass
from typing import Callable

from backend.config import settings
from backend.ingestion.document_parser import ParsedDoc, Section


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    index: int
    text: str
    section: str
    page: int | None
    token_count: int


def _render(title: str, section: Section, lines: list[str]) -> str:
    head = f"[{title}]"
    if section.heading_path:
        head += " " + " > ".join(section.heading_path)
    return head + "\n" + "\n".join(lines)


def _windows(lines: list[str], budget: int, overlap: int, count: Callable[[str], int]) -> list[list[str]]:
    """Greedy line windows within `budget` tokens, carrying ~`overlap` trailing tokens into the next."""
    out, cur, cur_t = [], [], 0
    for ln in lines:
        t = count(ln)
        if cur and cur_t + t > budget:
            out.append(cur)
            keep, kt = [], 0
            for prev in reversed(cur):
                pt = count(prev)
                if kt + pt > overlap:
                    break
                keep.insert(0, prev)
                kt += pt
            cur, cur_t = keep, kt
        cur.append(ln)
        cur_t += t
    if cur:
        out.append(cur)
    return out


def chunk_document(parsed: ParsedDoc, document_id: str, title: str, count: Callable[[str], int],
                   max_tokens: int | None = None, overlap: int | None = None,
                   min_tokens: int | None = None) -> list[Chunk]:
    max_tokens = max_tokens or settings.chunk_max_tokens
    overlap = settings.chunk_overlap_tokens if overlap is None else overlap
    min_tokens = settings.chunk_min_tokens if min_tokens is None else min_tokens

    pieces: list[tuple[Section, list[str]]] = []  # (section, lines) after splitting long sections
    for sec in parsed.sections:
        if not sec.lines:  # heading with no body: its heading is carried by the next piece's context
            continue
        prefix_t = count(_render(title, sec, []))
        budget = max(50, max_tokens - prefix_t)
        for w in _windows(sec.lines, budget, overlap, count):
            pieces.append((sec, w))

    # merge tiny pieces into the previous piece when the result still fits
    merged: list[tuple[Section, list[str]]] = []
    for sec, lines in pieces:
        text_t = count("\n".join(lines))
        if merged and text_t < min_tokens:
            psec, plines = merged[-1]
            combined = plines + ([f"## {sec.heading_path[-1]}"] if sec.heading_path and sec is not psec else []) + lines
            if count(_render(title, psec, combined)) <= max_tokens:
                merged[-1] = (psec, combined)
                continue
        merged.append((sec, lines))

    chunks = []
    for i, (sec, lines) in enumerate(merged):
        text = _render(title, sec, lines)
        chunks.append(Chunk(f"{document_id}_C{i:02d}", document_id, i, text,
                            " > ".join(sec.heading_path), sec.page, count(text)))
    return chunks
