"""Extract relationships from every chunk in Neo4j, save them with provenance, and score vs gold.

usage: python -m backend.knowledge_graph.run_extraction [--split dev|heldout|all] [--limit N] [--model NAME]
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.config import settings
from backend.evaluation.extraction_metrics import evaluate, is_prompt_dev
from backend.ingestion.document_loader import load_manifest
from backend.knowledge_graph.entity_extractor import EntityExtractor
from backend.knowledge_graph.graph_builder import get_driver
from backend.llm.gemini_client import GeminiClient

CHUNKS = """MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)
RETURN c.chunk_id AS chunk_id, c.document_id AS document_id, c.text AS text, d.title AS doc_title,
       d.type AS doc_type, d.date AS doc_date, c.tenant_id AS tenant_id, c.access_level AS access_level
ORDER BY c.chunk_id"""


def load_chunks(split: str, limit: int | None) -> list[dict]:
    drv = get_driver()
    with drv.session() as s:
        chunks = [dict(r) for r in s.run(CHUNKS)]
    drv.close()
    if split == "dev":
        chunks = [c for c in chunks if is_prompt_dev(c["document_id"])]
    elif split == "heldout":
        chunks = [c for c in chunks if not is_prompt_dev(c["document_id"])]
    return chunks[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "heldout", "all"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=settings.llm_fast_model)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    client = GeminiClient()
    extractor = EntityExtractor(client, a.model)
    chunks = load_chunks(a.split, a.limit)
    def safe(chunk):
        try:
            return extractor.extract(chunk)
        except Exception as e:  # e.g. API quota exhausted: keep what finished; the cache makes reruns resume
            return {"chunk_id": chunk["chunk_id"], "document_id": chunk["document_id"], "error": str(e)[:200]}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        attempted = list(ex.map(safe, chunks))
    failed = [r for r in attempted if "error" in r]
    results = [r for r in attempted if "error" not in r]
    if failed:
        print(f"INCOMPLETE: {len(failed)} of {len(chunks)} chunks failed (first error: {failed[0]['error'][:120]}). "
              "Re-run later; finished chunks are cached. Scoring only documents whose chunks all finished.")
        bad_docs = {r["document_id"] for r in failed}
        results = [r for r in results if r["document_id"] not in bad_docs]

    tag = f"{a.model}_{a.split}" + (f"_{a.limit}" if a.limit else "")
    out = Path(f"datasets/processed/extractions_{tag}.jsonl")
    out.write_text("\n".join(json.dumps(r) for r in results) + "\n")

    by_doc: dict[str, list] = {}
    for r in results:
        by_doc.setdefault(r["document_id"], []).extend(r["relations"])
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    manifest = [d for d in load_manifest() if d["document_id"] in by_doc]
    report = {"model": a.model, "split": a.split, "chunks": len(chunks), "chunks_failed": len(failed)}
    report["validation"] = dict(sum((Counter(r["stats"]) for r in results), Counter()))
    report["all"] = evaluate(world, manifest, by_doc)
    for name, pick in (("prompt_dev_docs", True), ("heldout_docs", False)):
        sub = [d for d in manifest if is_prompt_dev(d["document_id"]) == pick]
        if sub:
            report[name] = evaluate(world, sub, by_doc)
    report["llm_usage"] = {"calls": client.usage.calls, "cache_hits": client.usage.cache_hits,
                           "input_tokens": client.usage.input_tokens, "output_tokens": client.usage.output_tokens}
    Path(f"experiments/results/extraction_{tag}.json").write_text(json.dumps(report, indent=1))
    for name in ("prompt_dev_docs", "heldout_docs", "all"):
        if name in report:
            r = report[name]
            print(f"[{name}] docs={r['documents_scored']} relations P/R/F1 = {r['relations']['precision']}/"
                  f"{r['relations']['recall']}/{r['relations']['f1']}  entities F1 = {r['entities']['f1']}")
    print("validation:", report["validation"])
    print("usage:", report["llm_usage"])
    print("saved", out)


if __name__ == "__main__":
    main()
