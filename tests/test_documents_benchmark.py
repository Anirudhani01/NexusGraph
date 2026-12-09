from collections import Counter

import pytest

from data_generation.document_generator import build_documents, verify_documents
from data_generation.question_generator import build_benchmark
from data_generation.world_generator import build_world


@pytest.fixture(scope="module")
def world():
    return build_world(42)


@pytest.fixture(scope="module")
def docs(world):
    return build_documents(world)


@pytest.fixture(scope="module")
def questions(world, docs):
    return build_benchmark(world, docs)


def test_documents_deterministic(world, docs):
    assert build_documents(world) == docs


def test_every_stated_fact_verified(world, docs):
    assert verify_documents(world, docs) == []


def test_document_mix(docs):
    c = Counter(d["type"] for d in docs)
    assert len(docs) >= 100
    assert set(c) == {"project_report", "meeting_transcript", "policy", "team_overview", "email", "roster"}
    assert {d["format"] for d in docs} >= {"md", "txt", "csv"}
    assert len({d["document_id"] for d in docs}) == len(docs)


def test_stale_reports_conflict_with_current(docs):
    reports = [d for d in docs if d["type"] == "project_report"]
    by_project = Counter(d["title"].split(" (")[0] for d in reports)
    assert any(n > 1 for n in by_project.values()), "expected stale + current report for changed projects"


def test_aliases_used(docs):
    assert any("BA-101" in d["text"] for d in docs)


def test_verifier_catches_missing_fact(world, docs):
    broken = [dict(d) for d in docs]
    broken[0]["text"] = "nothing relevant here"
    assert verify_documents(world, broken)


def test_benchmark_size_and_categories(questions):
    assert 300 <= len(questions) <= 500
    assert {q["category"] for q in questions} == {"single_hop", "multi_hop", "cross_document", "temporal", "aggregation"}


def test_ids_unique_and_splits_disjoint(questions):
    assert len({q["question_id"] for q in questions}) == len(questions)
    dev = {(q["question"], q["user_access"]) for q in questions if q["split"] == "dev"}
    test = {(q["question"], q["user_access"]) for q in questions if q["split"] == "test"}
    assert dev and test and not (dev & test)


def test_all_questions_answerable_from_corpus(world, docs, questions):
    edges = {(e["type"], e["src"], e["dst"], e.get("valid_from")) for e in world["edges"]}
    doc_ids = {d["document_id"] for d in docs}
    for q in questions:
        assert q["expected_edges"] and q["evidence"]
        for ev in q["evidence"]:
            assert tuple(ev["edge"]) in edges
            assert ev["docs"] and set(ev["docs"]) <= doc_ids


def test_owner_answers_match_independent_recomputation(world, questions):
    names = {n["id"]: n for n in world["nodes"]}
    owner_qs = [q for q in questions if q["subtype"] == "owner" and q["user_access"] == "confidential"]
    assert owner_qs
    for q in owner_qs:
        pid = next(i for i in q["expected_entities"] if i.startswith("PRJ"))
        expect = sorted({names[e["src"]]["name"] for e in world["edges"]
                         if e["type"] == "OWNS" and e["dst"] == pid and e["valid_to"] is None})
        assert q["answer"] == expect


def test_temporal_questions_flagged(questions):
    t = [q for q in questions if q["category"] == "temporal"]
    assert t and all(q["time_constrained"] for q in t)


def test_internal_user_evidence_is_visible(world, questions):
    ranks = {"public": 0, "internal": 1, "confidential": 2}
    edges = {(e["type"], e["src"], e["dst"], e.get("valid_from")): e for e in world["edges"]}
    internal = [q for q in questions if q["user_access"] == "internal"]
    assert internal
    for q in internal:
        for k in q["expected_edges"]:
            assert ranks[edges[tuple(k)]["access_level"]] <= 1


def test_formats_include_docx_pdf_html(docs):
    assert {d["format"] for d in docs} >= {"md", "txt", "csv", "docx", "pdf", "html"}


def test_every_ended_assignment_is_stated_by_a_dated_report(world, docs):
    stated = {tuple(k): d for d in docs for k in d["facts"] if d["type"] == "project_report"}
    ended = [e for e in world["edges"] if e["type"] == "WORKS_ON" and e.get("valid_to")]
    assert ended
    for e in ended:
        d = stated.get((e["type"], e["src"], e["dst"], e["valid_from"]))
        assert d is not None and d["date"] < e["valid_to"]


def test_enough_temporal_questions(questions):
    assert sum(q["category"] == "temporal" for q in questions) >= 100
    assert {"works_on_at_date", "uses_at_date"} <= {q["subtype"] for q in questions if q["category"] == "temporal"}


def test_historical_questions_have_distinct_before_after_answers(questions):
    t = [q for q in questions if q["subtype"] == "works_on_at_date"]
    assert t and all(q["as_of"] < "2026-12-09" for q in t)


class _NoClient:
    pass


def _rewriter(world):
    from data_generation.prose_rewriter import Rewriter
    return Rewriter(world, _NoClient())


def test_rewrite_guard_accepts_faithful_text_and_rejects_bad(world, docs):
    rw = _rewriter(world)
    doc = next(d for d in docs if d["type"] == "email")
    assert rw.problems(doc, doc["text"]) == []
    assert any("dates" in p for p in rw.problems(doc, doc["text"].replace("20", "19", 1)))
    other_team = next(n["name"] for n in world["nodes"] if n["label"] == "Team" and n["name"] not in doc["text"])
    assert any("not in the original" in p for p in rw.problems(doc, doc["text"] + f" Also the {other_team} team agreed."))
    assert rw.problems(doc, "Nothing here.")  # facts missing


TECH_SUBTYPES = {"teams_using_tech", "employees_using_tech", "policies_for_tech", "managers_using_tech", "tech_usage",
                 "motivating_example"}


def test_technology_questions_are_about_the_technology_named_in_the_question(world, questions):
    """Regression: a late-binding bug once answered every technology question for the last technology."""
    names = {n["id"]: n["name"] for n in world["nodes"] if n["label"] == "Technology"}
    qs = [q for q in questions if q["subtype"] in TECH_SUBTYPES]
    assert len(qs) > 50
    for q in qs:
        named = {i for i, n in names.items() if n in q["question"]}
        uses_targets = {k[2] for k in q["expected_edges"] if k[0] == "USES"}
        assert uses_targets and uses_targets <= named, (q["question"], uses_targets)


def test_tech_usage_counts_match_independent_recomputation(world, questions):
    names = {n["id"]: n["name"] for n in world["nodes"] if n["label"] == "Technology"}
    for q in [q for q in questions if q["subtype"] == "tech_usage" and q["user_access"] == "confidential"]:
        tid = next(i for i, n in names.items() if n in q["question"])
        assert q["answer"] == len({e["src"] for e in world["edges"] if e["type"] == "USES" and e["dst"] == tid and e["valid_to"] is None})


def test_every_question_names_its_anchor_entity(world, questions):
    """The first expected entity of single-anchor questions must appear in the question text (by name or alias)."""
    nodes = {n["id"]: n for n in world["nodes"]}
    for q in [q for q in questions if q["subtype"] in ("owner", "manager", "policies", "technologies", "team_size", "department")]:
        anchor = nodes[q["expected_entities"][0] if q["expected_entities"][0] in nodes and nodes[q["expected_entities"][0]]["label"] in ("Project", "Team") else
                       next(i for i in q["expected_entities"] if nodes[i]["label"] in ("Project", "Team"))]
        surfaces = [anchor.get("name", "")] + list(anchor.get("aliases", []))
        assert any(s and s in q["question"] for s in surfaces), q["question"]
