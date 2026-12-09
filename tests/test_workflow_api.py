import pytest
from fastapi.testclient import TestClient

from backend.generation.answer_generator import AnswerOut
from backend.main import create_app
from backend.orchestration.nodes import budgets
from backend.orchestration.workflow import build_workflow, run_workflow

USER = {"user_id": "u1", "tenant_id": "acme", "access_level": "internal"}


def chunk(i, doc="D1"):
    return {"chunk_id": f"{doc}_C0{i}", "text": f"chunk text {i}", "section": "S", "page": None, "document_id": doc,
            "title": f"Doc {doc}", "date": "2026-12-09", "score": 0.9}


def fact(i, doc="D1"):
    return {"fact_id": f"G{i}", "hop": 1, "relation": "OWNS", "valid_from": "2025-01-01", "valid_to": None, "confidence": 1.0,
            "source_document_ids": [doc], "source_chunk_ids": [], "access_level": "internal",
            "src": {"label": "Team", "name": "Pune Platform", "date": None, "version": None},
            "dst": {"label": "Project", "name": "Data Lake", "date": None, "version": None}}


class FakeRetrievers:
    def __init__(self, nchunks=3, nfacts=2):
        self.calls, self.nchunks, self.nfacts = [], nchunks, nfacts

    def link(self, question, tenant_id, access_level):
        self.calls.append(("link", tenant_id, access_level))
        return [("Project", "Data Lake")]

    def vector(self, question, k, tenant_id, access_level):
        self.calls.append(("vector", k, tenant_id, access_level))
        return [chunk(i) for i in range(1, min(k, self.nchunks) + 1)]

    def graph(self, question, hops, max_facts, tenant_id, access_level):
        self.calls.append(("graph", hops, max_facts, tenant_id, access_level))
        return {"facts": [fact(i) for i in range(1, min(max_facts, self.nfacts) + 1)], "hops": hops or 1}


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def structured(self, prompt, schema, model=None):
        self.prompts.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


GOOD = AnswerOut(items=["Pune Platform"], citations=["C1", "G1"])
NOPE = AnswerOut(insufficient_evidence=True)


def run(strategy="hybrid", llm=None, retr=None, **kw):
    retr, llm = retr or FakeRetrievers(), llm or FakeLLM(GOOD)
    return run_workflow(build_workflow(retr, llm, "m"), "Which team owns Data Lake?", USER, strategy, **kw), retr, llm


def test_hybrid_uses_both_retrievers_resolves_citations_and_one_llm_call():
    res, retr, llm = run("hybrid")
    kinds = [c[0] for c in retr.calls]
    assert kinds == ["link", "vector", "graph"] and res["llm_calls"] == 1 and res["attempts"] == 1
    assert res["answer"]["items"] == ["Pune Platform"] and res["confidence"] == 1.0
    ids = {c["id"]: c for c in res["citations"]}
    assert ids["C1"]["type"] == "chunk" and ids["C1"]["document_id"] == "D1"
    assert ids["G1"]["type"] == "fact" and ids["G1"]["source"] == "Pune Platform" and ids["G1"]["valid_from"] == "2025-01-01"
    assert res["evidence_counts"] == {"chunks": 3, "facts": 2} and any("fused" in t for t in res["trace"])


def test_single_strategies_skip_the_other_retriever():
    _, r, _ = run("vector")
    assert [c[0] for c in r.calls] == ["link", "vector"]
    _, r, _ = run("graph", llm=FakeLLM(AnswerOut(items=["x"], citations=["G1"])))
    assert [c[0] for c in r.calls] == ["link", "graph"]


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        run("telepathy")


def test_weak_answer_triggers_one_wider_retry_then_stops():
    llm = FakeLLM(NOPE)  # never satisfied
    res, retr, llm = run("hybrid", llm=llm)
    assert res["attempts"] == 2 and res["llm_calls"] == 2 and len(llm.prompts) == 2  # bounded: no third attempt
    ks = [c[1] for c in retr.calls if c[0] == "vector"]
    assert ks == [5, 10], "retry must widen the vector budget"
    assert res["confidence"] == 0.0 and res["answer"]["insufficient_evidence"]


def test_retry_recovers_and_no_retry_when_first_answer_is_good():
    res, _, llm = run("hybrid", llm=FakeLLM(NOPE, GOOD))
    assert res["attempts"] == 2 and res["answer"]["items"] == ["Pune Platform"]
    res, _, _ = run("hybrid", llm=FakeLLM(GOOD))
    assert res["attempts"] == 1


def test_answer_without_valid_citations_is_retried_and_invalid_ids_are_dropped():
    bad = AnswerOut(items=["x"], citations=["C9", "G9"])
    res, _, _ = run("hybrid", llm=FakeLLM(bad, AnswerOut(items=["x"], citations=["C1", "C9"])))
    assert res["attempts"] == 2 and [c["id"] for c in res["citations"]] == ["C1"] and res["confidence"] == 0.5


def test_max_attempts_one_disables_retry():
    res, _, _ = run("hybrid", llm=FakeLLM(NOPE), max_attempts=1)
    assert res["attempts"] == 1 and res["llm_calls"] == 1


def test_user_tenant_and_access_reach_every_retriever():
    _, retr, _ = run("hybrid")
    for c in retr.calls:
        assert c[-2:] == ("acme", "internal") or c[1:] == ("acme", "internal")


def test_budgets():
    assert budgets("hybrid", 1, "Who manages X?") == {"k": 5, "facts": 40, "hops": None}
    assert budgets("vector", 1, "q")["k"] == 10 and budgets("vector", 1, "q")["facts"] == 0
    b = budgets("graph", 2, "Which employees work on projects that use X?")
    assert b["facts"] == 160 and b["hops"] == 3 and b["k"] == 0


# ---------- API
@pytest.fixture()
def client_and_retr():
    retr = FakeRetrievers()
    app = create_app(build_workflow(retr, FakeLLM(GOOD), "m"))
    return TestClient(app), retr


def test_health_and_auth_required(client_and_retr):
    c, _ = client_and_retr
    assert c.get("/health").json() == {"status": "ok"}
    assert c.post("/chat", json={"question": "Who owns Data Lake?"}).status_code == 401
    assert c.post("/chat", json={"question": "Who owns Data Lake?"}, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_chat_returns_answer_with_citations_and_uses_server_side_access(client_and_retr):
    c, retr = client_and_retr
    r = c.post("/chat", json={"question": "Which team owns Data Lake?", "strategy": "hybrid"},
               headers={"Authorization": "Bearer dev-public"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]["items"] == ["Pune Platform"] and body["citations"] and body["llm_calls"] == 1
    assert all(call[-1] == "public" for call in retr.calls)


def test_request_body_cannot_raise_access_level(client_and_retr):
    c, retr = client_and_retr
    r = c.post("/chat", json={"question": "Which team owns Data Lake?", "access_level": "confidential", "user_access": "confidential"},
               headers={"Authorization": "Bearer dev-internal"})
    assert r.status_code == 200
    assert {call[-1] for call in retr.calls} == {"internal"}


def test_validation_errors(client_and_retr):
    c, _ = client_and_retr
    h = {"Authorization": "Bearer dev-internal"}
    assert c.post("/chat", json={"question": "Who owns it?", "strategy": "magic"}, headers=h).status_code == 422
    assert c.post("/chat", json={"question": "x"}, headers=h).status_code == 422


def test_empty_evidence_costs_no_llm_call_and_no_retry():
    llm = FakeLLM(GOOD)
    res, _, llm = run("hybrid", llm=llm, retr=FakeRetrievers(nchunks=0, nfacts=0))
    assert res["llm_calls"] == 0 and llm.prompts == [] and res["attempts"] == 1
    assert res["answer"]["insufficient_evidence"] and res["citations"] == [] and res["confidence"] == 0.0


def test_chat_adaptive_strategy_reports_query_type(client_and_retr):
    c, _ = client_and_retr
    r = c.post("/chat", json={"question": "Which team owns Data Lake?", "strategy": "adaptive"},
               headers={"Authorization": "Bearer dev-internal"})
    assert r.status_code == 200
    assert r.json()["strategy"] == "graph" and r.json()["query_type"] == "single_hop"
