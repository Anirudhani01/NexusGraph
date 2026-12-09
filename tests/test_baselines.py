import json

import pytest
from pydantic import BaseModel

from backend.evaluation.answer_metrics import answer_metrics, citation_metrics
from backend.evaluation.benchmark import load_questions, mean_by
from backend.evaluation.retrieval_metrics import retrieval_metrics
from backend.generation.answer_generator import AnswerOut, build_prompt, format_evidence
from backend.llm.gemini_client import GeminiClient
from backend.retrieval.baselines import Evidence
from backend.retrieval.graph_retriever import EntityLinker, question_date, relation_hints


# ---------- relation hints / dates
def test_relation_hints_and_hops():
    types, hops = relation_hints("Which employees currently work on projects that use Neo4j?")
    assert set(types) == {"WORKS_ON", "USES"} and hops == 2
    types, hops = relation_hints("Who manages Banking Application?")
    assert types == ["MANAGES"] and hops == 1
    types, hops = relation_hints("Tell me about the company")  # no hint: all relations, one hop
    assert hops == 1 and "OWNS" in types and "USES" in types
    _, hops = relation_hints("Which employees work on projects that use X developed by team Y, and which policies govern them?")
    assert hops == 3  # capped by graph_max_hops


def test_question_date_defaults_to_today():
    assert question_date("Who managed Partner API on 2025-03-11?") == "2025-03-11"
    assert question_date("Who manages Partner API?") == "2026-12-09"


# ---------- entity linking (no database needed: feed the linker rows)
class _FakeSession:
    def __init__(self, rows): self.rows = rows
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def run(self, *a, **k):
        rows = self.rows
        class R:
            def data(self_): return rows
        return R()


class _FakeDriver:
    def __init__(self, rows): self.rows = rows
    def session(self): return _FakeSession(self.rows)


def _node(eid, label, name, aliases=(), access="internal"):
    return {"eid": eid, "label": label, "name": name, "aliases": list(aliases), "access": access, "tenant": "acme"}


def test_linker_prefers_longest_match_uses_aliases_and_respects_access():
    rows = [_node("1", "Project", "Banking Application", ["BA-101", "Banking App"]), _node("2", "Technology", "Neo4j"),
            _node("3", "Team", "Hyderabad Engineering"), _node("4", "Project", "Secret Thing", access="confidential"),
            _node("5", "Technology", "Banking"), ]
    lk = EntityLinker(_FakeDriver(rows))
    got = {(e.label, e.name) for e in lk.link("Who works on BA-101 and what neo4j version?", access_level="internal")}
    assert got == {("Project", "Banking Application"), ("Technology", "Neo4j")}
    assert {e.name for e in lk.link("Who manages Banking Application?")} == {"Banking Application"}  # not the shorter 'Banking'
    assert lk.link("Who owns Secret Thing?", access_level="internal") == []
    assert [e.name for e in lk.link("Who owns Secret Thing?", access_level="confidential")] == ["Secret Thing"]
    assert lk.link("Who owns Banking Application?", tenant_id="other") == []


# ---------- metrics
Q = {"question_id": "Q1", "answer_type": "set", "answer": ["Hyderabad Engineering", "Pune Platform"],
     "evidence": [{"edge": ["a"], "docs": ["D1", "D2"]}, {"edge": ["b"], "docs": ["D3"]}]}
CH = lambda eid, doc: {"eid": eid, "document_id": doc, "date": "2026-12-09", "text": f"text {eid}"}


def test_retrieval_metrics_recall_mrr_ndcg():
    ev = Evidence("B1", chunks=[CH("C1", "D9"), CH("C2", "D1"), CH("C3", "D3")])
    m = retrieval_metrics(Q, ev, {"D1": 1, "D2": 1, "D3": 1}, k=10)
    assert m["evidence_recall"] == 1.0 and m["hit"] == 1.0 and m["mrr"] == pytest.approx(1 / 2)
    assert 0 < m["ndcg"] < 1 and m["precision_at_k"] == pytest.approx(2 / 3)
    empty = retrieval_metrics(Q, Evidence("B1"), {}, k=10)
    assert empty["evidence_recall"] == 0.0 and empty["hit"] == 0.0


def test_answer_metrics_sets_counts_and_formatting():
    exact = answer_metrics(Q, AnswerOut(items=["the Hyderabad Engineering.", "Pune Platform"]))
    assert exact["exact_match"] == 1.0 and exact["f1"] == 1.0
    part = answer_metrics(Q, AnswerOut(items=["Pune Platform", "Wrong Team"]))
    assert part["exact_match"] == 0.0 and part["precision"] == 0.5 and part["recall"] == 0.5
    assert answer_metrics(Q, AnswerOut(items=[]))["f1"] == 0.0
    cq = {"answer_type": "count", "answer": 4}
    assert answer_metrics(cq, AnswerOut(count=4))["exact_match"] == 1.0 and answer_metrics(cq, AnswerOut(count=3))["f1"] == 0.0


def test_citation_metrics_validates_ids_and_checks_relevance():
    ev = Evidence("B1", chunks=[CH("C1", "D1"), CH("C2", "D9")],
                  facts=[{"fact_id": "G1", "source_document_ids": ["D3"]}])
    out = AnswerOut(items=["x"], citations=["[C1]", "g1", "C2", "C7"])  # C7 does not exist
    m = citation_metrics(Q, out, ev)
    assert m["invalid_citations"] == 1 and m["citation_precision"] == pytest.approx(2 / 4)
    assert m["citation_coverage"] == 1.0
    assert citation_metrics(Q, AnswerOut(), ev)["citation_precision"] == 0.0


# ---------- prompt construction, sampling, budget guard
def test_prompt_contains_numbered_evidence_and_rules():
    ev = Evidence("B2", facts=[{"fact_id": "G1", "relation": "OWNS", "valid_from": "2025-01-01", "valid_to": None,
                                "source_document_ids": ["D1"], "src": {"label": "Team", "name": "Pune Platform", "date": None, "version": None},
                                "dst": {"label": "Project", "name": "Data Lake", "date": None, "version": None}}])
    p = build_prompt({"question": "Which team owns Data Lake?"}, ev)
    assert '[G1] Team "Pune Platform" -OWNS-> Project "Data Lake" | valid from 2025-01-01' in p
    assert "ONLY the evidence" in p and "Today is 2026-12-09" in p
    assert "(no evidence was retrieved)" in format_evidence(Evidence("B1"))


def test_stratified_sampling_is_deterministic_and_balanced():
    a, b = load_questions("dev", 3, None), load_questions("dev", 3, None)
    assert [q["question_id"] for q in a] == [q["question_id"] for q in b]
    assert {q["category"] for q in a} == {"single_hop", "multi_hop", "cross_document", "temporal", "aggregation"}
    assert all(sum(q["category"] == c for q in a) == 3 for c in {q["category"] for q in a})
    assert all(q["split"] == "dev" for q in a)


def test_mean_by_groups():
    rs = [{"category": "a", "f1": 1.0}, {"category": "a", "f1": 0.0}, {"category": "b", "f1": 1.0}]
    assert mean_by(rs, ["f1"], "category")["a"] == {"n": 2, "f1": 0.5}


class _S(BaseModel):
    x: str


def test_cache_probe_does_not_call_the_api(tmp_path):
    c = GeminiClient(cache_dir=str(tmp_path))
    assert not c.is_cached_structured("p", _S, "m")
    c._key("m", "p", _S.__name__ + json.dumps(_S.model_json_schema(), sort_keys=True)).write_text('{"x": "1"}')
    assert c.is_cached_structured("p", _S, "m")
