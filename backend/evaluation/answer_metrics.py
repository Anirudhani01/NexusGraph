"""Answer and citation metrics (deterministic; no LLM judge)."""
import re

from backend.evaluation.retrieval_metrics import required_docs
from backend.generation.answer_generator import AnswerOut
from backend.retrieval.baselines import Evidence


def _n(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip().lower()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s.;:,]+$", "", s)
    m = re.match(r"^(.*?)[\s,]*[(\[]?(\d{4}-\d{2}-\d{2})[)\]]?$", s)  # "title, 2025-06-02" == "title (2025-06-02)"
    return f"{m.group(1)} ({m.group(2)})" if m and m.group(1) else s


def answer_metrics(q: dict, out: AnswerOut) -> dict:
    if q["answer_type"] == "count":
        ok = out.count is not None and out.count == q["answer"]
        return {"exact_match": float(ok), "f1": float(ok), "precision": float(ok), "recall": float(ok),
                "abstained": float(out.insufficient_evidence)}
    gold, pred = {_n(x) for x in q["answer"]}, {_n(x) for x in out.items}
    tp = len(gold & pred)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    return {"exact_match": float(gold == pred), "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "abstained": float(out.insufficient_evidence)}


def citation_metrics(q: dict, out: AnswerOut, ev: Evidence) -> dict:
    """Precision: cited evidence that really backs a needed edge. Coverage: needed edges backed by a cited item."""
    by_id = {c["eid"]: {c["document_id"]} for c in ev.chunks} | {f["fact_id"]: set(f["source_document_ids"]) for f in ev.facts}
    cited = [re.sub(r"[\[\]\s]", "", c).upper() for c in out.citations]
    valid = [c for c in cited if c in by_id]
    need = required_docs(q)
    relevant = [c for c in valid if by_id[c] & need]
    cited_docs = set().union(*[by_id[c] for c in valid]) if valid else set()
    covered = sum(1 for e in q["evidence"] if cited_docs & set(e["docs"]))
    return {"citation_precision": len(relevant) / len(cited) if cited else 0.0,
            "citation_coverage": covered / len(q["evidence"]), "invalid_citations": len(cited) - len(valid)}
