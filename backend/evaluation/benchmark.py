"""Run a system on a benchmark split and report retrieval, answer, citation and efficiency metrics.

usage: python -m backend.evaluation.benchmark --system b1|b2|b3|b4|b5 [--classifier rule|llm] [--split dev] [--per-category N] [--limit N]
                                              [--retrieval-only] [--max-calls N] [--tag NAME]

Retrieval metrics cost no LLM calls. Answer generation is budget-guarded: the number of uncached
LLM calls is counted first and the run aborts if it exceeds --max-calls.
"""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.config import settings
from backend.evaluation.answer_metrics import answer_metrics, citation_metrics
from backend.evaluation.extraction_metrics import Scorer
from backend.evaluation.retrieval_metrics import retrieval_metrics
from backend.generation.answer_generator import AnswerOut, build_prompt, generate_answer
from backend.knowledge_graph.graph_builder import get_driver
from backend.llm.gemini_client import GeminiClient
from backend.llm.groq_client import GroqClient
from backend.orchestration.query_analyzer import LLMClassifier, RuleClassifier
from backend.retrieval.aeg import AEGConfig, AEGGraphRAG
from backend.retrieval.baselines import AdaptiveRAG, GraphOnly, HybridRAG, VectorRAG

SYSTEMS = {"b1": VectorRAG, "b2": GraphOnly, "b3": HybridRAG, "b4": AdaptiveRAG, "b5": AEGGraphRAG}


def load_questions(split: str, per_category: int | None, limit: int | None, seed: int = 5) -> list[dict]:
    qs = json.loads(Path(f"datasets/benchmark/{split}.json").read_text())
    if per_category:
        by = defaultdict(list)
        for q in qs:
            by[q["category"]].append(q)
        rng = random.Random(seed)
        qs = []
        for cat in sorted(by):
            items = sorted(by[cat], key=lambda q: q["question_id"])
            rng.shuffle(items)
            qs += items[:per_category]
    return qs[:limit]


def mean_by(records: list[dict], keys: list[str], group: str | None = None) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[r[group] if group else "all"].append(r)
    return {g: {"n": len(rs), **{k: round(statistics.mean(r[k] for r in rs if k in r), 4) for k in keys
                                 if any(k in r for r in rs)}} for g, rs in sorted(groups.items())}


def percentile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=list(SYSTEMS))
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--per-category", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--max-calls", type=int, default=120)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--classifier", default="rule", choices=["rule", "llm"], help="B4/B5")
    ap.add_argument("--aeg", default="", help="B5 overrides, e.g. tau=0.4,beta=0.5,expansion=0 (see AEGConfig)")
    a = ap.parse_args()
    if a.split == "test":
        print("NOTE: the test split is for final evaluation only.")

    questions = load_questions(a.split, a.per_category, a.limit)
    driver = get_driver()
    clf_client = None
    if a.system in ("b4", "b5"):
        clf_client = GeminiClient() if a.classifier == "llm" else None
        classifier = LLMClassifier(clf_client) if clf_client else RuleClassifier()
        clf_todo = sum(not classifier.is_cached(q["question"]) for q in questions) if clf_client else 0
        print(f"classifier={a.classifier}: {clf_todo} uncached classifier calls")
        if clf_todo > a.max_calls:
            raise SystemExit(f"ABORT: {clf_todo} classifier calls exceed --max-calls {a.max_calls}")
        if a.system == "b4":
            system = AdaptiveRAG(driver, classifier)
        else:
            cfg = AEGConfig()
            for kv in filter(None, a.aeg.split(",")):
                k, v = kv.split("=")
                setattr(cfg, k, type(getattr(cfg, k))(float(v)) if isinstance(getattr(cfg, k), (int, float)) and not isinstance(getattr(cfg, k), bool) else bool(int(v)))
            system = AEGGraphRAG(driver, classifier, cfg)
    else:
        system = SYSTEMS[a.system](driver)
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    scorer = Scorer(world)
    with driver.session() as s:
        chunks_per_doc = {r["d"]: r["n"] for r in s.run("MATCH (d:Document)-[:HAS_CHUNK]->(c) RETURN d.document_id AS d, count(c) AS n")}

    records, evidences = [], []
    for q in questions:
        ev = system.retrieve(q)
        evidences.append(ev)
        gold_triples = {scorer._gold_triple(scorer.ix.edges[tuple(k)]) for k in q["expected_edges"]}
        rec = {"question_id": q["question_id"], "category": q["category"], "subtype": q["subtype"],
               "user_access": q["user_access"], "prompt_tokens_est": len(build_prompt(q, ev)) // 4, "latency_s": ev.meta["latency_s"], "graph_queries": ev.meta["graph_queries"],
               **({"strategy": ev.meta["strategy"], "query_type": ev.meta["query_type"]} if a.system in ("b4", "b5") else {}),
               **retrieval_metrics(q, ev, chunks_per_doc, k=settings.retrieval_k, scorer=scorer, gold_triples=gold_triples)}
        records.append(rec)
    keys = ["prompt_tokens_est", "evidence_recall", "hit", "mrr", "ndcg", "precision_at_k", "edge_recall", "edge_precision", "gepa", "path_exact", "ere", "n_retrieved_docs"]

    if settings.generation_provider == "groq":
        client, gen_model = GroqClient(), settings.groq_model
    else:
        client, gen_model = GeminiClient(), settings.llm_generation_model
    usage0 = (client.usage.calls, client.usage.input_tokens, client.usage.output_tokens)
    if not a.retrieval_only:
        prompts = [build_prompt(q, ev) for q, ev in zip(questions, evidences)]
        todo = sum(not client.is_cached_structured(p, AnswerOut, gen_model) for p in prompts)
        print(f"{len(questions)} questions; {todo} need LLM calls ({len(questions) - todo} cached); cap {a.max_calls}")
        if todo > a.max_calls:
            raise SystemExit(f"ABORT: {todo} uncached LLM calls exceed --max-calls {a.max_calls}. "
                             "Use --per-category/--limit or raise the cap deliberately.")

        def run(i):
            try:
                return generate_answer(client, questions[i], evidences[i], gen_model)
            except Exception as e:  # e.g. quota: keep going, mark as failed
                return str(e)[:150]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            outs = list(ex.map(run, range(len(questions))))
        failed = 0
        for q, ev, rec, out in zip(questions, evidences, records, outs):
            if isinstance(out, str):
                failed += 1
                rec["failed"] = 1.0
                continue
            rec.update(answer_metrics(q, out) | citation_metrics(q, out, ev))
            rec["answer"] = out.count if q["answer_type"] == "count" else out.items
            rec["citations"] = out.citations
        keys += ["exact_match", "f1", "precision", "recall", "abstained", "citation_precision", "citation_coverage", "invalid_citations"]
        if failed:
            print(f"WARNING: {failed} questions failed (see first error in records); rerun later, finished ones are cached")
    calls = client.usage.calls - usage0[0]
    if clf_client:
        calls += clf_client.usage.calls
    tag = f"{a.system}_{a.split}{'_' + a.tag if a.tag else ''}"
    Path("experiments/runs").mkdir(parents=True, exist_ok=True)
    Path(f"experiments/runs/{tag}.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    ok = [r for r in records if not r.get("failed")]
    lat = [r["latency_s"] for r in records]
    summary = {"system": a.system, "split": a.split, "n_questions": len(questions), "answered": len(ok) if not a.retrieval_only else 0,
               "overall": mean_by(ok, keys)["all"], "by_category": mean_by(ok, keys, "category"),
               "by_user_access": mean_by(ok, keys, "user_access"),
               "efficiency": {"retrieval_latency_mean_s": round(statistics.mean(lat), 4), "retrieval_latency_p95_s": round(percentile(lat, .95), 4),
                              "llm_calls": calls, "input_tokens": client.usage.input_tokens - usage0[1],
                              "classifier_input_tokens": clf_client.usage.input_tokens if clf_client else 0,
                              "output_tokens": client.usage.output_tokens - usage0[2],
                              "graph_queries_per_question": round(statistics.mean(r["graph_queries"] for r in records), 2)},
               "route_mix": dict(Counter(f"{r['query_type']}->{r['strategy']}" for r in records)) if a.system in ("b4", "b5") else None,
               "classifier": a.classifier if a.system in ("b4", "b5") else None, "aeg": a.aeg or None,
               "generation_model": None if a.retrieval_only else f"{settings.generation_provider}:{gen_model}"}
    Path(f"experiments/results/{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"overall": summary["overall"], "efficiency": summary["efficiency"]}, indent=1))
    for cat, m in summary["by_category"].items():
        print(f"  {cat:15s} n={m['n']:3d} " + " ".join(f"{k}={m[k]}" for k in ("evidence_recall", "mrr", "edge_recall", "f1", "exact_match", "citation_coverage") if k in m))
    driver.close()


if __name__ == "__main__":
    main()
