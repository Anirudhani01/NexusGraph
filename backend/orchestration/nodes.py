"""Workflow nodes. Each node takes the state and returns a partial update. Dependencies are injected so the
workflow can be tested without a database or an LLM."""
import re
from dataclasses import dataclass
from typing import Any, Protocol

from backend.config import settings
from backend.generation.answer_generator import AnswerOut, generate_answer
from backend.orchestration.query_analyzer import RuleClassifier, route
from backend.orchestration.state import GraphRAGState
from backend.retrieval.baselines import Evidence
from backend.retrieval.graph_retriever import EntityLinker, graph_search, relation_hints
from backend.retrieval.vector_retriever import vector_search

STRATEGIES = ("vector", "graph", "hybrid", "adaptive")


class Retrievers(Protocol):
    def link(self, question: str, tenant_id: str, access_level: str) -> list[tuple[str, str]]: ...
    def vector(self, question: str, k: int, tenant_id: str, access_level: str) -> list[dict]: ...
    def graph(self, question: str, hops: int | None, max_facts: int, tenant_id: str, access_level: str) -> dict: ...


class DbRetrievers:
    def __init__(self, driver, linker: EntityLinker | None = None):
        self.driver = driver
        self.linker = linker or EntityLinker(driver)

    def link(self, question, tenant_id, access_level):
        return [(e.label, e.name) for e in self.linker.link(question, tenant_id, access_level)]

    def vector(self, question, k, tenant_id, access_level):
        return vector_search(self.driver, question, k=k, tenant_id=tenant_id, access_level=access_level)

    def graph(self, question, hops, max_facts, tenant_id, access_level):
        return graph_search(self.driver, self.linker, question, tenant_id=tenant_id, access_level=access_level,
                            max_hops=hops, max_facts=max_facts)


def budgets(strategy: str, attempt: int, question: str) -> dict:
    """Retrieval budgets per strategy. A retry (attempt > 1) widens retrieval, within hard caps."""
    k = {"vector": settings.retrieval_k, "hybrid": settings.hybrid_chunks}.get(strategy, 0)
    facts = {"graph": settings.graph_max_facts, "hybrid": settings.hybrid_facts}.get(strategy, 0)
    hops = None  # None = let the relation hints decide
    if attempt > 1:
        k, facts = min(k * 2, 20), min(facts * 2, 160)
        hops = min(relation_hints(question)[1] + 1, settings.graph_max_hops)
    return {"k": k, "facts": facts, "hops": hops}


@dataclass
class Nodes:
    retrievers: Retrievers
    llm_client: Any
    gen_model: str
    classifier: Any = None  # used when strategy == "adaptive"; defaults to the rule-based classifier

    # ---- analysis
    def entity_extractor(self, s: GraphRAGState) -> dict:
        ents = self.retrievers.link(s["question"], s["tenant_id"], s["user_access"])
        return {"entities": ents, "trace": s.get("trace", []) + [f"linked {len(ents)} entities"]}

    def strategy_selector(self, s: GraphRAGState) -> dict:
        strat = s.get("strategy", "hybrid")
        if strat not in STRATEGIES:
            raise ValueError(f"unknown strategy {strat!r}")
        base = {"attempt": s.get("attempt", 1)}
        if strat != "adaptive":
            return base | {"retrieval_strategy": strat, "query_type": "unclassified",
                           "trace": s["trace"] + [f"strategy={strat} (fixed)"]}
        a = (self.classifier or RuleClassifier()).classify(s["question"])
        chosen = route(a, len(s.get("entities", [])))
        return base | {"retrieval_strategy": chosen, "query_type": a.query_type,
                       "trace": s["trace"] + [f"adaptive: classified {a.query_type} ({a.method}) -> {chosen}"]}

    # ---- retrieval
    def vector_retriever(self, s: GraphRAGState) -> dict:
        b = budgets(s["retrieval_strategy"], s["attempt"], s["question"])
        if not b["k"]:
            return {"vector_results": []}
        rows = self.retrievers.vector(s["question"], b["k"], s["tenant_id"], s["user_access"])
        return {"vector_results": rows, "trace": s["trace"] + [f"vector: {len(rows)} chunks (k={b['k']})"]}

    def graph_retriever(self, s: GraphRAGState) -> dict:
        b = budgets(s["retrieval_strategy"], s["attempt"], s["question"])
        if not b["facts"]:
            return {"graph_results": {"facts": []}}
        g = self.retrievers.graph(s["question"], b["hops"], b["facts"], s["tenant_id"], s["user_access"])
        return {"graph_results": g, "trace": s["trace"] + [f"graph: {len(g['facts'])} facts, {g.get('hops')} hops"]}

    def evidence_fusion(self, s: GraphRAGState) -> dict:
        chunks = [{"eid": f"C{i}", **r} for i, r in enumerate(s.get("vector_results", []), 1)]
        facts = list(s.get("graph_results", {}).get("facts", []))
        ev = Evidence(s["retrieval_strategy"], chunks=chunks, facts=facts,
                      meta={"aliases": s.get("graph_results", {}).get("aliases", [])})
        return {"evidence": ev, "trace": s["trace"] + [f"fused {len(chunks)} chunks + {len(facts)} facts"]}

    # ---- generation and checking
    def answer_generator(self, s: GraphRAGState) -> dict:
        ev = s["evidence"]
        if not ev.chunks and not ev.facts:  # nothing retrieved (e.g. nothing the user may see): no LLM call needed
            return {"answer": AnswerOut(insufficient_evidence=True).model_dump(), "llm_calls": s.get("llm_calls", 0),
                    "trace": s["trace"] + ["no evidence retrieved: answered 'insufficient' without calling the LLM"]}
        out = generate_answer(self.llm_client, {"question": s["question"]}, ev, self.gen_model)
        return {"answer": out.model_dump(), "llm_calls": s.get("llm_calls", 0) + 1,
                "trace": s["trace"] + [f"answered (attempt {s['attempt']}, insufficient={out.insufficient_evidence})"]}

    def citation_validator(self, s: GraphRAGState) -> dict:
        ev: Evidence = s["evidence"]
        by_id = {c["eid"]: c for c in ev.chunks} | {f["fact_id"]: f for f in ev.facts}
        cited = [re.sub(r"[\[\]\s]", "", c).upper() for c in s["answer"]["citations"]]
        valid = list(dict.fromkeys(c for c in cited if c in by_id))
        resolved = []
        for cid in valid:
            x = by_id[cid]
            if cid.startswith("C"):
                resolved.append({"id": cid, "type": "chunk", "document_id": x["document_id"], "title": x["title"],
                                 "date": x["date"], "section": x.get("section"), "snippet": x["text"][:240]})
            else:
                resolved.append({"id": cid, "type": "fact", "relation": x["relation"], "source": x["src"]["name"],
                                 "target": x["dst"]["name"], "valid_from": x["valid_from"], "valid_to": x["valid_to"],
                                 "document_ids": x["source_document_ids"]})
        # heuristic confidence: share of cited ids that exist in the evidence; zero if the model abstained
        conf = 0.0 if s["answer"]["insufficient_evidence"] or not cited else round(len(valid) / len(cited), 2)
        return {"citations": resolved, "confidence": conf,
                "trace": s["trace"] + [f"citations: {len(valid)}/{len(cited)} valid, confidence={conf}"]}

    # ---- bounded retry
    def evidence_expander(self, s: GraphRAGState) -> dict:
        return {"attempt": s["attempt"] + 1, "trace": s["trace"] + ["retrying with wider retrieval"]}

    def needs_retry(self, s: GraphRAGState) -> str:
        weak = s["answer"]["insufficient_evidence"] or not s["citations"]
        has_evidence = bool(s["evidence"].chunks or s["evidence"].facts)  # widening cannot conjure evidence from nothing
        return "retry" if weak and has_evidence and s["attempt"] < s.get("max_attempts", settings.max_attempts) else "done"
