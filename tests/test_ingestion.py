import json
import re
from pathlib import Path

import pytest

from backend.ingestion.chunking import chunk_document
from backend.ingestion.document_parser import ParsedDoc, Section, parse_document
from data_generation.document_generator import build_documents, verify_documents
from data_generation.file_writers import write_document
from data_generation.world_generator import build_world

wc = lambda t: len(t.split())  # whitespace token counter: keeps unit tests fast and model-free


@pytest.fixture(scope="module")
def world():
    return build_world(42)


@pytest.fixture(scope="module")
def docs(world):
    return build_documents(world)


# ---------- parsers
@pytest.mark.parametrize("fmt", ["md", "docx", "pdf", "html"])
def test_structured_formats_keep_headings_and_content(docs, tmp_path, fmt):
    d = next(x for x in docs if x["type"] == "project_report" and x["date"] == "2026-12-09")
    path = tmp_path / f"r.{fmt}"
    write_document(d | {"format": fmt}, path)
    parsed = parse_document(path, d["title"])
    heads = [s.heading_path for s in parsed.sections]
    assert heads[0][0].startswith("Project Report:")
    assert any(h[-1] == "Team members" for h in heads if len(h) > 1)
    body = " ".join(s.body for s in parsed.sections)
    assert "works on" in body or "working on" in body or "Team members" in body
    if fmt == "pdf":
        assert parsed.n_pages == 1 and all(s.page == 1 for s in parsed.sections)


def test_txt_and_csv(docs, tmp_path):
    m = next(x for x in docs if x["type"] == "meeting_transcript")
    p = tmp_path / "m.txt"
    p.write_text(m["text"])
    assert parse_document(p).sections and "Date:" in parse_document(p).sections[0].body
    r = next(x for x in docs if x["type"] == "roster")
    p = tmp_path / "r.csv"
    p.write_text(r["text"])
    sec = parse_document(p, r["title"]).sections
    assert sec[0].heading_path[0] == r["title"] and sec[0].lines[0].startswith("employee: ")


def test_unsupported_format(tmp_path):
    p = tmp_path / "x.xyz"
    p.write_text("x")
    with pytest.raises(ValueError):
        parse_document(p)


# ---------- chunker
def test_long_section_is_split_with_overlap_and_budget():
    lines = [f"line {i} " + "word " * 9 for i in range(60)]  # 11 tokens per line
    parsed = ParsedDoc([Section(["Doc", "Big"], lines)])
    chunks = chunk_document(parsed, "D1", "Doc", wc, max_tokens=100, overlap=22, min_tokens=10)
    assert len(chunks) > 1
    assert all(c.token_count <= 100 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id == "D1_C00"
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.text.splitlines()) & set(b.text.splitlines()) - {a.text.splitlines()[0]}, "no overlap"
    covered = " ".join(c.text for c in chunks)
    assert all(f"line {i} " in covered for i in range(60)), "lines lost"


def test_tiny_sections_merge_and_every_chunk_has_title():
    parsed = ParsedDoc([Section(["T", f"S{i}"], [f"fact {i}"]) for i in range(4)])
    chunks = chunk_document(parsed, "D2", "My Title", wc, max_tokens=100, overlap=10, min_tokens=60)
    assert len(chunks) == 1
    assert all(c.text.startswith("[My Title]") for c in chunks)
    assert all(f"fact {i}" in chunks[0].text for i in range(4))


def test_chunker_is_deterministic(docs, tmp_path):
    d = docs[0]
    p = tmp_path / "a.md"
    p.write_text(d["text"])
    a = chunk_document(parse_document(p), d["document_id"], d["title"], wc)
    b = chunk_document(parse_document(p), d["document_id"], d["title"], wc)
    assert [c.text for c in a] == [c.text for c in b]


# ---------- the real generated corpus (skipped if `make data` has not run)
MANIFEST = Path("datasets/raw/manifest.json")


@pytest.mark.skipif(not MANIFEST.exists(), reason="corpus not generated")
def test_real_corpus_parses_and_chunks_without_losing_facts():
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    rebuilt = []
    for d in manifest:
        chunks = chunk_document(parse_document(d["path"], d["title"]), d["document_id"], d["title"], wc)
        assert chunks, d["document_id"]
        rebuilt.append(d | {"text": "\n".join(c.text for c in chunks)})
    assert verify_documents(world, rebuilt) == []
