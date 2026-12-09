"""Ingest documents: parse -> chunk -> embed -> store Document/Chunk nodes in Neo4j.

Idempotent: nodes MERGE on document_id / chunk_id, and a document's stale chunks
(from a previous run with different chunking) are removed before re-adding.
"""
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from backend.ingestion import embeddings
from backend.ingestion.chunking import Chunk, chunk_document
from backend.ingestion.document_loader import load_manifest
from backend.ingestion.document_parser import parse_document
from backend.knowledge_graph.graph_builder import get_driver
from backend.knowledge_graph.schema import apply_schema


def prepare(docs: list[dict], count=embeddings.count_tokens) -> list[tuple[dict, list[Chunk]]]:
    out = []
    for d in docs:
        parsed = parse_document(d["path"], d["title"])
        chunks = chunk_document(parsed, d["document_id"], d["title"], count)
        if not chunks:
            raise ValueError(f"{d['document_id']}: produced no chunks")
        out.append((d, chunks))
    return out


def store(driver, prepared: list[tuple[dict, list[Chunk]]], vectors: dict[str, list[float]], batch: int = 200):
    now = datetime.now(timezone.utc).isoformat()
    doc_rows, chunk_rows = [], []
    for d, chunks in prepared:
        doc_rows.append({"document_id": d["document_id"], "title": d["title"], "type": d["type"], "format": d["format"],
                         "date": d["date"], "path": d["path"], "tenant_id": d["tenant_id"],
                         "access_level": d["access_level"], "created_at": now})
        for c in chunks:
            chunk_rows.append({"chunk_id": c.chunk_id, "document_id": c.document_id, "index": c.index, "text": c.text,
                               "section": c.section, "page": c.page, "token_count": c.token_count,
                               "embedding": vectors[c.chunk_id], "doc_date": d["date"], "tenant_id": d["tenant_id"],
                               "access_level": d["access_level"], "created_at": now})
    with driver.session() as s:
        s.run("UNWIND $rows AS r MERGE (d:Document {document_id: r.document_id}) SET d += r", rows=doc_rows)
        # drop chunks left over from an earlier run of these documents
        s.run("MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) WHERE d.document_id IN $ids AND NOT c.chunk_id IN $keep "
              "DETACH DELETE c", ids=[r["document_id"] for r in doc_rows], keep=[r["chunk_id"] for r in chunk_rows])
        for i in range(0, len(chunk_rows), batch):
            s.run("UNWIND $rows AS r MERGE (c:Chunk {chunk_id: r.chunk_id}) SET c += r "
                  "WITH c, r MATCH (d:Document {document_id: r.document_id}) "
                  "MERGE (d)-[h:HAS_CHUNK]->(c) SET h.tenant_id = r.tenant_id, h.access_level = r.access_level",
                  rows=chunk_rows[i:i + batch])


def ingest(driver, manifest: str = "datasets/raw/manifest.json", limit: int | None = None) -> dict:
    docs = load_manifest(manifest)[:limit]
    prepared = prepare(docs)
    chunks = [c for _, cs in prepared for c in cs]
    vecs = embeddings.embed_passages([c.text for c in chunks])
    store(driver, prepared, {c.chunk_id: v for c, v in zip(chunks, vecs)})
    tokens = [c.token_count for c in chunks]
    return {"documents": len(docs), "chunks": len(chunks), "max_tokens": max(tokens),
            "mean_tokens": round(sum(tokens) / len(tokens), 1), "by_format": dict(Counter(d["format"] for d in docs))}


if __name__ == "__main__":
    drv = get_driver()
    apply_schema(drv)
    print(ingest(drv))
    drv.close()
