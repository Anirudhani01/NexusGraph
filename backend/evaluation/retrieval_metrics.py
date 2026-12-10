"""Retrieval metrics against the evidence documents/edges each benchmark question requires.

Evidence recall@K: of the gold edges the question needs, the share that are backed by at least one
retrieved document (documents are the common currency, so vector and graph systems are comparable).
Hit@K: at least one needed edge is backed. MRR / nDCG@K: ranked chunks (vector systems), where a chunk
is relevant if its document backs a needed edge. Graph systems additionally get edge recall: needed
gold edges present among the retrieved graph facts.
"""
import math

from backend.retrieval.baselines import Evidence


def retrieved_docs(ev: Evidence) -> list[str]:
    docs = [c["document_id"] for c in ev.chunks]
    for f in ev.facts:
        docs += f["source_document_ids"]
    return docs


def required_docs(q: dict) -> set[str]:
    return {d for e in q["evidence"] for d in e["docs"]}


def retrieval_metrics(q: dict, ev: Evidence, chunks_per_doc: dict[str, int], k: int = 10, scorer=None,
                      gold_triples: set | None = None) -> dict:
    got = set(retrieved_docs(ev))
    covered = sum(1 for e in q["evidence"] if got & set(e["docs"]))
    out = {"evidence_recall": covered / len(q["evidence"]), "hit": float(covered > 0), "n_retrieved_docs": len(got)}
    need = required_docs(q)
    if ev.chunks:
        rel = [1 if c["document_id"] in need else 0 for c in ev.chunks[:k]]
        out["mrr"] = next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
        dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
        n_rel_total = sum(chunks_per_doc.get(d, 1) for d in need)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, n_rel_total)))
        out["ndcg"] = dcg / ideal if ideal else 0.0
        out["precision_at_k"] = sum(rel) / max(len(rel), 1)
    if ev.facts and scorer is not None and gold_triples is not None:
        trip = [(scorer.ext_key({"type": f["src"]["label"], "name": f["src"]["name"], "date": f["src"].get("date")}),
                 f["relation"],
                 scorer.ext_key({"type": f["dst"]["label"], "name": f["dst"]["name"], "date": f["dst"].get("date")}))
                for f in ev.facts]
        have = set(trip)
        out["edge_recall"] = len(have & gold_triples) / len(gold_triples) if gold_triples else 0.0
        # precision among facts of the relation types the question needs: counts stale or irrelevant edges
        types = {t[1] for t in gold_triples}
        same = {h for h in have if h[1] in types}
        out["edge_precision"] = len(same & gold_triples) / len(same) if same else 0.0
        # GEPA: share of the expected evidence edges retrieved; path_exact: all of them retrieved
        out["gepa"] = out["edge_recall"]
        out["path_exact"] = float(bool(gold_triples) and gold_triples <= have)
    # ERE: relevant retrieved evidence items / all retrieved evidence items (facts in the gold path, chunks from needed documents)
    if (ev.facts or ev.chunks) and gold_triples is not None and scorer is not None:
        rel_f = sum(1 for t in (trip if ev.facts else []) if t in gold_triples)
        rel_c = sum(1 for c in ev.chunks if c["document_id"] in need)
        out["ere"] = (rel_f + rel_c) / (len(ev.facts) + len(ev.chunks))
    return out
