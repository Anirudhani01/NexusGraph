import pytest

from backend.evaluation.extraction_metrics import Scorer, evaluate, gold_key, is_prompt_dev
from backend.knowledge_graph.entity_extractor import EntityExtractor
from backend.knowledge_graph.extraction_schema import EntityRef, Extraction, Relation
from backend.knowledge_graph.provenance import provenance, validate_relation
from data_generation.document_generator import build_documents
from data_generation.file_writers import write_document
from data_generation.world_generator import build_world

CHUNK = {"chunk_id": "D1_C00", "document_id": "D1", "doc_title": "Report", "doc_type": "project_report",
         "doc_date": "2026-12-09", "tenant_id": "acme", "access_level": "internal",
         "text": "The Hyderabad Engineering team owns Banking Application (BA-101) since 2025-01-01."}


def ref(t, n, **kw):
    return EntityRef(type=t, name=n, **kw)


def rel(src, r, dst, **kw):
    return Relation(source=src, relation=r, target=dst, evidence=kw.pop("evidence", "x"), **kw)


TEAM, PROJ = ref("Team", "Hyderabad Engineering"), ref("Project", "Banking Application", aliases=["BA-101"])


def test_valid_relation_kept_and_flipped_when_reversed():
    v, st = validate_relation(rel(TEAM, "OWNS", PROJ, valid_from="2025-01-01"), CHUNK["text"])
    assert st == "ok" and v.valid_from == "2025-01-01"
    v, st = validate_relation(rel(PROJ, "OWNS", TEAM), CHUNK["text"])  # reversed direction
    assert st == "flipped" and v.source.type == "Team" and v.target.type == "Project"


def test_invalid_types_ungrounded_and_bad_dates_dropped():
    assert validate_relation(rel(TEAM, "USES", PROJ), CHUNK["text"]) == (None, "dropped_invalid_types")
    ghost = ref("Team", "Nonexistent Squad")
    assert validate_relation(rel(ghost, "OWNS", PROJ), CHUNK["text"]) == (None, "dropped_ungrounded")
    assert validate_relation(rel(TEAM, "OWNS", PROJ, valid_from="2026-05-01", valid_to="2025-01-01"), CHUNK["text"]) == (None, "dropped_bad_dates")
    v, _ = validate_relation(rel(TEAM, "OWNS", PROJ, valid_from="last spring"), CHUNK["text"])
    assert v.valid_from is None  # malformed date discarded, relation kept


def test_alias_counts_as_grounding():
    only_alias = ref("Project", "Unknown Name", aliases=["BA-101"])
    v, st = validate_relation(rel(TEAM, "OWNS", only_alias), CHUNK["text"])
    assert v is not None and st == "ok"


def test_provenance_fields_and_confidence_rule():
    quote = "The Hyderabad Engineering team owns Banking Application"
    v, _ = validate_relation(rel(TEAM, "OWNS", PROJ, evidence=quote), CHUNK["text"])
    p = provenance(v, CHUNK, "m")
    assert p["confidence"] == 1.0 and p["source_chunk_id"] == "D1_C00" and p["source_document_id"] == "D1"
    assert p["extraction_method"] == "llm:m" and p["tenant_id"] == "acme" and p["access_level"] == "internal"
    assert p["observed_at"] == "2026-12-09"
    v2, _ = validate_relation(rel(TEAM, "OWNS", PROJ, evidence="paraphrased claim"), CHUNK["text"])
    assert provenance(v2, CHUNK, "m")["confidence"] == 0.8  # endpoints grounded, quote not verbatim


class FakeClient:
    def structured(self, prompt, schema, model=None):
        assert "Hyderabad Engineering team owns" in prompt and "-[OWNS]->" in prompt
        return Extraction(relationships=[rel(TEAM, "OWNS", PROJ), rel(TEAM, "USES", PROJ), rel(ref("Team", "Ghost"), "OWNS", PROJ)])


def test_extractor_counts_and_keeps_only_valid():
    out = EntityExtractor(FakeClient(), "m").extract(CHUNK)
    assert out["stats"] == {"raw": 3, "ok": 1, "flipped": 0, "dropped_invalid_types": 1, "dropped_ungrounded": 1, "dropped_bad_dates": 0}
    assert len(out["relations"]) == 1


# ---------- scoring
@pytest.fixture(scope="module")
def world():
    return build_world(42)


def _ref_of(node):
    t = node["label"]
    return {"type": t, "name": node.get("name") or node.get("title") or node.get("description"),
            "aliases": [], "version": None, "date": node.get("date")}


def _as_extracted(world, d):
    nodes = {n["id"]: n for n in world["nodes"]}
    edges = {(e["type"], e["src"], e["dst"], e.get("valid_from")): e for e in world["edges"]}
    out = []
    for k in d["facts"]:
        e = edges[tuple(k)]
        out.append({"source": _ref_of(nodes[e["src"]]), "relation": e["type"], "target": _ref_of(nodes[e["dst"]]),
                    "valid_from": e.get("valid_from"), "valid_to": e.get("valid_to")})
    return out


@pytest.fixture(scope="module")
def manifest(world, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("docs")
    docs = [d for d in build_documents(world) if d["type"] in ("project_report", "email")][:6]
    man = []
    for d in docs:
        p = tmp / f"{d['document_id']}.md"
        write_document(d | {"format": "md"}, p)
        man.append({"document_id": d["document_id"], "type": d["type"], "format": "md", "title": d["title"],
                    "path": str(p), "facts": d["facts"]})
    return man, docs


def test_scorer_normalisation(world):
    sc = Scorer(world)
    proj = next(n for n in world["nodes"] if n["label"] == "Project")
    assert sc.ext_key({"type": "Project", "name": proj["aliases"][0], "aliases": []}) == gold_key(proj)
    team = next(n for n in world["nodes"] if n["label"] == "Team")
    assert sc.ext_key({"type": "Team", "name": f"The {team['name']} team"}) == gold_key(team)
    pol = next(n for n in world["nodes"] if n["label"] == "Policy")
    assert sc.ext_key({"type": "Policy", "name": f"the {pol['title']} v2.0"}) == gold_key(pol)


def test_perfect_extraction_scores_one_and_errors_are_penalised(world, manifest):
    man, docs = manifest
    by_doc = {d["document_id"]: _as_extracted(world, d) for d in docs}
    r = evaluate(world, man, by_doc)
    assert r["relations"]["f1"] == 1.0 and r["entities"]["f1"] == 1.0
    first = man[0]["document_id"]
    dropped = {k: list(v) for k, v in by_doc.items()}
    dropped[first] = dropped[first][1:]
    assert evaluate(world, man, dropped)["relations"]["recall"] < 1.0
    wrong = {k: list(v) for k, v in by_doc.items()}
    extra = dict(wrong[first][0], relation="MANAGES")  # asserts a relation the document never states
    wrong[first] = wrong[first] + [extra]
    assert evaluate(world, man, wrong)["relations"]["precision"] < 1.0


def test_prompt_dev_split_is_stable_and_about_a_fifth():
    ids = [f"DOC{i:03d}" for i in range(1, 211)]
    share = sum(is_prompt_dev(i) for i in ids) / len(ids)
    assert 0.1 < share < 0.3 and [is_prompt_dev(i) for i in ids] == [is_prompt_dev(i) for i in ids]
