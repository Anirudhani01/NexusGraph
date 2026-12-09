"""Resolve extracted mentions into canonical entities, score each stage against gold, build the Neo4j graph.

usage: python -m backend.knowledge_graph.run_resolution [--extractions PATH] [--no-write] [--no-llm]
"""
import argparse
import json
from pathlib import Path

from backend.config import settings
from backend.evaluation.resolution_metrics import evaluate_resolution
from backend.ingestion import embeddings
from backend.ingestion.document_loader import load_manifest
from backend.knowledge_graph.entity_resolution import STAGES, resolve
from backend.knowledge_graph.graph_builder import clear_entity_layer, get_driver, write_resolved_graph

DEFAULT = "datasets/processed/extractions_gemini-3.5-flash-lite_all.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractions", default=DEFAULT)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()

    relations = [r for line in open(a.extractions) for r in json.loads(line)["relations"]]
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    manifest = load_manifest()
    judge = None
    if not a.no_llm and settings.groq_api_key:
        from backend.llm.groq_client import GroqClient
        judge = GroqClient()

    report, final = {}, None
    print(f"{len(relations)} extracted relations")
    print(f"{'stage':22s} {'entities':>8s} {'pair-F1':>8s} {'pair-P':>7s} {'pair-R':>7s} {'over':>5s} {'split':>5s} {'edge-F1':>8s}")
    for name, cfg in STAGES.items():
        res = resolve(relations, cfg, embed_fn=embeddings.embed_passages if cfg.embedding else None,
                      judge=judge if cfg.llm else None)
        ev = evaluate_resolution(world, manifest, relations, res)
        report[name] = {"stats": res.stats, **ev}
        p = ev["pairwise_overall"]
        print(f"{name:22s} {res.stats['entities']:8d} {p['f1']:8.4f} {p['precision']:7.4f} {p['recall']:7.4f} "
              f"{ev['entities']['over_merged_clusters']:5d} {ev['entities']['split_gold_entities']:5d} {ev['graph_edges']['f1']:8.4f}")
        final = res
    Path("experiments/results/resolution.json").write_text(json.dumps(report, indent=1))
    last = report[list(STAGES)[-1]]
    print("final pairwise by type:", {k: v["f1"] for k, v in last["pairwise_by_type"].items()})
    print("final stats:", last["stats"])
    if not a.no_write:
        drv = get_driver()
        clear_entity_layer(drv)
        print("written to Neo4j:", write_resolved_graph(drv, final))
        drv.close()


if __name__ == "__main__":
    main()
