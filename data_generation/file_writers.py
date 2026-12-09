"""Write generated document text as md/txt/csv/html/docx/pdf, and read it back.

The document text is markdown-like ("# heading", "## heading", "- bullet", plain lines).
read_text() extracts text from the written file so we can verify that facts
survive each format (the same extraction idea is reused by the week-3 parsers).
"""
import html
import re
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from fpdf import FPDF

_UNICODE_FIXES = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                  "•": "-", " ": " ", "…": "..."}


def _latin1(s: str) -> str:
    for k, v in _UNICODE_FIXES.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _write_docx(text: str, path: Path):
    doc = DocxDocument()
    for line in text.splitlines():
        if line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("- "):
            doc.add_paragraph(line[2:], style="List Bullet")
        elif line.strip():
            doc.add_paragraph(line)
    doc.save(str(path))


def _write_pdf(text: str, path: Path):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    for line in text.splitlines():
        line = _latin1(line)
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 9, line[2:])
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 8, line[3:])
        else:
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, line if line.strip() else " ")
    pdf.output(str(path))


def _write_html(text: str, title: str, path: Path):
    out, in_list = [], False
    for line in text.splitlines():
        li = line.startswith("- ")
        if in_list and not li:
            out.append("</ul>")
            in_list = False
        if line.startswith("# "):
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif li:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        out.append("</ul>")
    path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>"
                    f"<body>\n" + "\n".join(out) + "\n</body></html>")


def write_document(doc: dict, path: Path):
    fmt = doc["format"]
    if fmt == "docx":
        _write_docx(doc["text"], path)
    elif fmt == "pdf":
        _write_pdf(doc["text"], path)
    elif fmt == "html":
        _write_html(doc["text"], doc["title"], path)
    else:  # md, txt, csv
        path.write_text(doc["text"])


def read_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".docx":
        return "\n".join(p.text for p in DocxDocument(str(path)).paragraphs)
    if ext == ".pdf":
        with pymupdf.open(str(path)) as pdf:
            return "\n".join(page.get_text() for page in pdf)
    if ext == ".html":
        raw = path.read_text()
        raw = re.sub(r"<title>.*?</title>", "", raw, flags=re.S)
        return html.unescape(re.sub(r"<[^>]+>", "\n", raw))
    return path.read_text()
