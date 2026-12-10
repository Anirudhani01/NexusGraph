from backend.generation.answer_generator import AnswerOut, format_evidence
from backend.orchestration.query_analyzer import LLMClassifier, QueryAnalysis, RuleClassifier, route
from backend.orchestration.workflow import build_workflow, run_workflow
from backend.retrieval.baselines import Evidence
from backend.retrieval.graph_retriever import inferred_ended
from test_workflow_api import USER, FakeRetrievers, fact


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def structured(self, prompt, schema, model=None):
        self.prompts.append(prompt)
        if schema.__name__ == "_Out":
            return schema(query_type="multi_hop", as_of=None)
        return AnswerOut(items=["Data Lake"], citations=["G1"])

    def is_cached_structured(self, *a, **k):
        return False


def test_rule_classifier_types_and_date():
    c = RuleClassifier()
    assert c.classify("How many projects does the Pune team own?").query_type == "aggregation"
    t = c.classify("Who managed Atlas on 2025-10-01?")
    assert (t.query_type, t.as_of) == ("temporal", "2025-10-01")
    assert c.classify("Which projects were affected by decisions made in meetings?").query_type == "cross_document"
    assert c.classify("Who manages the projects that use Redis?").query_type == "multi_hop"
    assert c.classify("Which department does Atlas belong to?").query_type == "single_hop"


def test_aggregation_beats_temporal_and_were_is_not_temporal():
    c = RuleClassifier()
    assert c.classify("How many employees worked on Atlas on 2025-01-01?").query_type == "aggregation"
    assert c.classify("Which projects were affected by decisions?").query_type != "temporal"


def test_route_falls_back_to_vector_when_no_entity_is_known():
    a = QueryAnalysis("single_hop")
    assert route(a, n_linked=3) == "graph"
    assert route(a, n_linked=0) == "vector"
    assert route(QueryAnalysis("cross_document"), n_linked=None) == "hybrid"


def test_llm_classifier_falls_back_to_rules_on_error():
    class Boom:
        def structured(self, *a, **k):
            raise RuntimeError("quota")
    a = LLMClassifier(Boom()).classify("How many projects use Redis?")
    assert (a.query_type, a.method) == ("aggregation", "rule-fallback")


def test_llm_classifier_uses_structured_output():
    llm = FakeLLM()
    a = LLMClassifier(llm).classify("anything")
    assert (a.query_type, a.method) == ("multi_hop", "llm") and len(llm.prompts) == 1


def row(rel="WORKS_ON", vt=None, last="2025-06-01", latest="2026-12-09"):
    return {"rel": rel, "valid_to": vt, "last_obs": last, "a_latest": latest}


def test_inferred_end_only_for_time_varying_edges_without_explicit_end():
    assert inferred_ended(row(), "2025-06-12")           # last confirmed 06-01, later docs omit it
    assert not inferred_ended(row(), "2025-05-20")       # asked about a date it was still confirmed
    assert not inferred_ended(row(last="2026-12-09"), "2026-12-09")  # present in the newest snapshot
    assert not inferred_ended(row(vt="2025-09-01"), "2025-12-01")   # explicit end date is handled by the Cypher filter
    assert not inferred_ended(row(rel="DISCUSSED_IN"), "2025-06-12")  # events do not end
    assert not inferred_ended(row(last=None), "2025-06-12")


def test_alias_note_in_evidence():
    ev = Evidence("B2", facts=[{**fact(1), "fact_id": "G1"}], meta={"aliases": [("dv-117", "Project", "Document Vault")]})
    text = format_evidence(ev)
    assert text.startswith('(Names in the question: "dv-117" is Project "Document Vault"')
    assert "Names in the question" not in format_evidence(Evidence("B2", facts=ev.facts))


def test_adaptive_workflow_routes_and_skips_unneeded_retrieval():
    r = FakeRetrievers()
    app = build_workflow(r, FakeLLM(), "m")
    out = run_workflow(app, "Which department does Data Lake belong to?", USER, strategy="adaptive")
    assert out["query_type"] == "single_hop" and out["strategy"] == "graph"
    assert not any(c[0] == "vector" for c in r.calls)           # graph route: no vector search at all
    out2 = run_workflow(build_workflow(FakeRetrievers(), FakeLLM(), "m"), "Which projects were affected by decisions?", USER, "adaptive")
    assert out2["strategy"] == "hybrid"


def test_adaptive_workflow_without_known_entities_uses_vector():
    class NoEntities(FakeRetrievers):
        def link(self, *a):
            return []
    r = NoEntities()
    out = run_workflow(build_workflow(r, FakeLLM(), "m"), "What is our travel policy?", USER, strategy="adaptive")
    assert out["strategy"] == "vector"


def test_meeting_answers_match_regardless_of_date_format():
    from backend.evaluation.answer_metrics import _n
    assert _n("Atlas steering meeting, 2025-06-02") == _n("Atlas steering meeting (2025-06-02)") == "atlas steering meeting (2025-06-02)"
    assert _n("The Data Lake.") == "data lake"
    assert _n("2025-06-02") == "2025-06-02"
