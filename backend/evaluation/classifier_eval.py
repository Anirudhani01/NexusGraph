"""Evaluate the query classifiers against the benchmark's question categories.

usage: python -m backend.evaluation.classifier_eval [--split dev] [--llm] [--max-calls 220] [--file PATH]
The rule classifier is free. The LLM classifier makes one cached fast-model call per question (budget-guarded).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from backend.llm.gemini_client import GeminiClient
from backend.orchestration.query_analyzer import QUERY_TYPES, LLMClassifier, RuleClassifier


def evaluate(clf, qs: list[dict]) -> dict:
    conf = defaultdict(Counter)
    as_of_ok = as_of_n = fallbacks = 0
    for q in qs:
        a = clf.classify(q["question"])
        fallbacks += a.method == "rule-fallback"  # LLM call failed: this answer came from the rules, not the LLM
        conf[q["category"]][a.query_type] += 1
        if q.get("as_of") and q["category"] == "temporal":
            as_of_n += 1
            as_of_ok += a.as_of == q["as_of"]
    per = {c: round(conf[c][c] / sum(conf[c].values()), 3) for c in QUERY_TYPES if conf[c]}
    total = sum(conf[c][c] for c in conf) / len(qs)
    return {"fallbacks": fallbacks, "accuracy": round(total, 3), "per_category": per, "confusion": {c: dict(v) for c, v in conf.items()},
            "as_of_accuracy": round(as_of_ok / as_of_n, 3) if as_of_n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--max-calls", type=int, default=220)
    ap.add_argument("--file", help="question file to use instead of the split (e.g. the paraphrased dev sample)")
    a = ap.parse_args()
    path = a.file or f"datasets/benchmark/{a.split}.json"
    qs = json.loads(Path(path).read_text())
    out = {"split": a.split, "file": path, "n": len(qs), "rule": evaluate(RuleClassifier(), qs)}
    if a.llm:
        client = GeminiClient()
        llm = LLMClassifier(client)
        todo = sum(not llm.is_cached(q["question"]) for q in qs)
        print(f"{todo} uncached classifier calls (cap {a.max_calls})")
        if todo > a.max_calls:
            raise SystemExit("ABORT: over budget")
        out["llm"] = evaluate(llm, qs) | {"llm_calls": client.usage.calls, "input_tokens": client.usage.input_tokens}
        if out["llm"]["fallbacks"]:
            print(f"WARNING: {out['llm']['fallbacks']} questions fell back to rules (quota?); rerun, finished calls are cached."
                  " The accuracy below is NOT a pure LLM result.")
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    name = Path(a.file).stem if a.file else f"classifier_{a.split}"
    Path(f"experiments/results/{name}.json").write_text(json.dumps(out, indent=1))
    for k in ("rule", "llm"):
        if k in out:
            print(k, out[k]["accuracy"], out[k]["per_category"], "as_of", out[k]["as_of_accuracy"])
            for c, v in out[k]["confusion"].items():
                print("   ", c, v)


if __name__ == "__main__":
    main()
