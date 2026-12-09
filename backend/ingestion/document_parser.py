"""Parse md/txt/html/docx/pdf/csv into sections, keeping headings and (for PDF) page numbers.

Every format is first normalised to markdown-like lines ("# h1", "## h2", "- item", text),
each tagged with a page number when known, then split into sections by heading.
"""
import csv
import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

Line = tuple[str, int | None]  # (text, page)


@dataclass
class Section:
    heading_path: list[str]
    lines: list[str]
    page: int | None = None

    @property
    def body(self) -> str:
        return "\n".join(self.lines).strip()


@dataclass
class ParsedDoc:
    sections: list[Section] = field(default_factory=list)
    n_pages: int | None = None


def _sections_from_lines(lines: list[Line]) -> list[Section]:
    sections: list[Section] = []
    title, h2 = None, None
    cur: Section | None = None
    for text, page in lines:
        text = text.rstrip()
        if not text.strip():
            continue
        if text.startswith("# "):
            title, h2 = text[2:].strip(), None
            cur = Section([title], [], page)
            sections.append(cur)
        elif text.startswith("## "):
            h2 = text[3:].strip()
            cur = Section(([title] if title else []) + [h2], [], page)
            sections.append(cur)
        else:
            if cur is None:
                cur = Section([], [], page)
                sections.append(cur)
            cur.lines.append(text)
    return [s for s in sections if s.body or s.heading_path]


class _HTMLBlocks(HTMLParser):
    TAGS = {"h1": "# ", "h2": "## ", "li": "- ", "p": ""}

    def __init__(self):
        super().__init__()
        self.out, self._tag, self._buf, self._in_title = [], None, [], False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.TAGS:
            self._tag, self._buf = tag, []

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag == self._tag:
            self.out.append((self.TAGS[tag] + "".join(self._buf).strip(), None))
            self._tag = None

    def handle_data(self, data):
        if self._tag and not self._in_title:
            self._buf.append(data)


def _parse_text(path: Path) -> ParsedDoc:
    return ParsedDoc(_sections_from_lines([(l, None) for l in path.read_text().splitlines()]))


def _parse_html(path: Path) -> ParsedDoc:
    p = _HTMLBlocks()
    p.feed(path.read_text())
    return ParsedDoc(_sections_from_lines([(html.unescape(t), pg) for t, pg in p.out]))


def _parse_docx(path: Path) -> ParsedDoc:
    d = DocxDocument(str(path))
    lines: list[Line] = []
    for para in d.paragraphs:
        style, txt = para.style.name or "", para.text
        if style.startswith("Heading 1") or style == "Title":
            lines.append(("# " + txt, None))
        elif style.startswith("Heading 2"):
            lines.append(("## " + txt, None))
        elif "List" in style:
            lines.append(("- " + txt, None))
        else:
            lines.append((txt, None))
    for table in d.tables:  # tables: one line per row
        for row in table.rows:
            lines.append((" | ".join(c.text.strip() for c in row.cells), None))
    return ParsedDoc(_sections_from_lines(lines))


def _parse_pdf(path: Path) -> ParsedDoc:
    lines: list[Line] = []
    with pymupdf.open(str(path)) as pdf:
        n = len(pdf)
        for pno, page in enumerate(pdf, start=1):
            for block in page.get_text("dict")["blocks"]:
                for ln in block.get("lines", []):
                    spans = [s for s in ln["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = " ".join(s["text"].strip() for s in spans)
                    size = max(s["size"] for s in spans)
                    prefix = "# " if size >= 15 else "## " if size >= 12.5 else ""
                    lines.append((prefix + text, pno))
    # a wrapped bullet continues on the next un-bulleted line: join continuation lines to the bullet
    merged: list[Line] = []
    for text, pg in lines:
        if merged and not text.startswith(("# ", "## ", "- ")) and merged[-1][0].startswith("- "):
            merged[-1] = (merged[-1][0] + " " + text, merged[-1][1])
        else:
            merged.append((text, pg))
    return ParsedDoc(_sections_from_lines(merged), n_pages=n)


def _parse_csv(path: Path, title: str, rows_per_section: int = 15) -> ParsedDoc:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    sections = []
    for i in range(0, len(rows), rows_per_section):
        part = rows[i:i + rows_per_section]
        lines = ["; ".join(f"{k}: {v}" for k, v in r.items()) for r in part]
        sections.append(Section([title, f"rows {i + 1}-{i + len(part)}"], lines))
    return ParsedDoc(sections)


def parse_document(path: str | Path, title: str = "") -> ParsedDoc:
    path = Path(path)
    ext = path.suffix.lower().lstrip(".")
    if ext in ("md", "txt"):
        return _parse_text(path)
    if ext == "html":
        return _parse_html(path)
    if ext == "docx":
        return _parse_docx(path)
    if ext == "pdf":
        return _parse_pdf(path)
    if ext == "csv":
        return _parse_csv(path, title or path.stem)
    raise ValueError(f"unsupported format: {ext}")
