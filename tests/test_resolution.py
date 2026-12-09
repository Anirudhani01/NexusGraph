import math

import pytest

from backend.evaluation.resolution_metrics import evaluate_resolution
from backend.knowledge_graph.entity_resolution import STAGES, ResolverConfig, Verdict, resolve
from backend.knowledge_graph.graph_builder import aggregate_edges
from data_generation.document_generator import build_documents
from data_generation.file_writers import write_document
from data_generation.world_generator import build_world


def E(t, name, aliases=(), version=None, date=None):
    return {"type": t, "name": name, "aliases": list(aliases), "version": version, "date": date}


def R(src, rel, dst, doc="D1", chunk=None, vf=None, vt=None, access="internal", conf=1.0, observed="2026-12-09"):
    return {"source": src, "relation": rel, "target": dst, "valid_from": vf, "valid_to": vt, "confidence": conf,
            "evidence": "x", "source_chunk_id": chunk or f"{doc}_C00", "source_document_id": doc, "observed_at": observed,
            "extraction_method": "llm:m", "tenant_id": "acme", "access_level": access, "created_at": "t", "updated_at": "t"}


FULL = ResolverConfig(embedding=False, llm=False)


def names(res, t):
    return sorted(c.name for c in res.clusters.values() if c.type == t)


def test_exact_and_cosmetic_normalisation():
    rels = [R(E("Team", "the Pune Platform team"), "OWNS", E("Project", "Fraud Detection")),
            R(E("Team", "Pune Platform"), "OWNS", E("Project", "Data Lake"), doc="D2")]
    assert names(resolve(rels, FULL), "Team") == ["Pune Platform"]


def test_alias_cooccurrence_merges_code_with_name_only_when_enabled():
    rels = [R(E("Team", "T"), "OWNS", E("Project", "Banking Application", aliases=["BA-101"])),
            R(E("Employee", "Rahul Singh"), "WORKS_ON", E("Project", "BA-101"), doc="D2")]
    merged = resolve(rels, FULL)
    assert names(merged, "Project") == ["Banking Application"]
    assert "BA-101" in next(c for c in merged.clusters.values() if c.type == "Project").aliases
    split = resolve(rels, ResolverConfig(True, False, True, False, False))
    assert len(names(split, "Project")) == 2


def test_scoped_decisions_requirements_and_meetings():
    m1, m2 = E("Meeting", "Steering meeting", date="2025-01-01"), E("Meeting", "Steering meeting", date="2025-02-01")
    d = E("Decision", "Delay launch by one quarter")
    rels = [R(m1, "PRODUCED", d, doc="D1"), R(m2, "PRODUCED", d, doc="D2"),
            R(d, "AFFECTS", E("Project", "P1"), doc="D1"), R(d, "AFFECTS", E("Project", "P1"), doc="D2"),
            R(E("Project", "P1"), "HAS_REQUIREMENT", E("Requirement", "Encrypt data at rest"), doc="D3"),
            R(E("Project", "P2"), "HAS_REQUIREMENT", E("Requirement", "Encrypt data at rest."), doc="D4"),
            R(E("Project", "P1"), "HAS_REQUIREMENT", E("Requirement", "to encrypt data at rest"), doc="D5")]
    res = resolve(rels, FULL)
    assert len([c for c in res.clusters.values() if c.type == "Meeting"]) == 2   # same title, different dates
    assert len([c for c in res.clusters.values() if c.type == "Decision"]) == 2  # same words, different meetings
    reqs = [c for c in res.clusters.values() if c.type == "Requirement"]
    assert len(reqs) == 2  # one per project; P1's "to encrypt..." wording normalises to P1's requirement
    flat = resolve(rels, ResolverConfig(True, True, False, False, False))
    assert len([c for c in flat.clusters.values() if c.type == "Decision"]) == 1  # name-only identity over-merges


def test_policy_versions_and_unversioned_means_latest():
    rels = [R(E("Policy", "Enterprise Security Policy", version="2.0"), "SUPERSEDES",
              E("Policy", "Enterprise Security Policy", version="1.0")),
            R(E("Project", "P1"), "GOVERNED_BY", E("Policy", "the Enterprise Security Policy"), doc="D2")]
    res = resolve(rels, FULL)
    pols = {c.props["version"]: c for c in res.clusters.values() if c.type == "Policy"}
    assert set(pols) == {"1.0", "2.0"}
    gov = next(r for r in res.relations if r["relation"] == "GOVERNED_BY")
    assert gov["dst_cid"] == pols["2.0"].cid


def test_type_reconciliation_by_majority_and_invalid_relations_dropped():
    sys_e, tech_e = E("System", "Monitoring Platform"), E("Technology", "Monitoring Platform")
    rels = [R(E("Project", "P1"), "DEPENDS_ON", sys_e, doc=f"D{i}") for i in range(3)]
    rels.append(R(E("Project", "P2"), "USES", tech_e, doc="D9"))  # minority label: becomes System, USES is then invalid
    res = resolve(rels, FULL)
    assert names(res, "System") == ["Monitoring Platform"] and names(res, "Technology") == []
    assert res.stats["retyped_mentions"] == 1 and res.stats["relations_dropped_after_retype"] == 1


def _fake_embed(texts):  # identical vectors for the two near-duplicate names, orthogonal otherwise
    out = []
    for t in texts:
        v = [0.0, 0.0, 0.0]
        v[0 if "Singh" in t else 1 if "Sing" in t else 2] = 1.0
        if "Sing" in t:
            v = [0.7071, 0.7071, 0.0]
        out.append(v)
    return out


class _Judge:
    def __init__(self, same):
        self.same, self.calls = same, 0

    def structured(self, prompt, schema):
        self.calls += 1
        return Verdict(same=self.same, reason="test")


def test_embedding_needs_context_vetoes_cooccurrence_and_defers_to_judge():
    cfg = ResolverConfig(emb_merge=0.9, emb_ask=0.5, llm=True)
    a, b = E("Employee", "Rahul Singh"), E("Employee", "Rahul Sing")
    team = E("Team", "Pune Platform")
    # same relationship context in different chunks -> merged without any LLM call
    ctx = [R(a, "MEMBER_OF", team, doc="D1"), R(b, "MEMBER_OF", team, doc="D2")]
    res = resolve(ctx, cfg, embed_fn=lambda t: [[1.0, 0.0] if "Singh" in x else [0.95, 0.312] for x in t], judge=_Judge(False))
    assert len(names(res, "Employee")) == 1 and res.stats.get("merges_embedding_context") == 1
    # both names in the same chunk => different people, never merged
    same_chunk = [R(a, "MEMBER_OF", team, doc="D1", chunk="C1"), R(b, "MEMBER_OF", team, doc="D1", chunk="C1")]
    assert len(names(resolve(same_chunk, cfg, embed_fn=lambda t: [[1.0, 0.0]] * len(t), judge=_Judge(True)), "Employee")) == 2
    # no shared context: ambiguous -> LLM judge decides; "no" keeps them apart, "yes" merges
    lone = [R(a, "MEMBER_OF", E("Team", "T1"), doc="D1"), R(b, "MEMBER_OF", E("Team", "T2"), doc="D2")]
    emb = lambda t: [[1.0, 0.0] if "Singh" in x or "T1" in x else [0.95, 0.312] if "Sing" in x else [0.0, 1.0] for x in t]
    j = _Judge(False)
    assert len(names(resolve(lone, cfg, embed_fn=emb, judge=j), "Employee")) == 2 and j.calls >= 1
    assert len(names(resolve(lone, cfg, embed_fn=emb, judge=_Judge(True)), "Employee")) == 1
    assert len(names(resolve(lone, ResolverConfig(emb_merge=0.9, emb_ask=0.5, llm=False), embed_fn=emb), "Employee")) == 2


def test_ids_are_deterministic_and_prefixed():
    rels = [R(E("Employee", "Rahul Singh"), "WORKS_IN", E("Department", "Engineering"))]
    a, b = resolve(rels, FULL), resolve(list(reversed(rels)), FULL)
    assert set(a.clusters) == set(b.clusters) and all(c.startswith(("EMP-", "DEP-")) for c in a.clusters)


# ---------- scoring against gold, using perfect extractions of real generated documents
@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    world = build_world(42)
    tmp = tmp_path_factory.mktemp("res")
    docs = build_documents(world)
    pick = [d for d in docs if d["type"] == "policy" and any("SUPERSEDES" in k for k in d["facts"])][:2]
    pick += [d for d in docs if d["type"] == "meeting_transcript"][:3] + [d for d in docs if d["type"] == "project_report"][:3]
    nodes = {n["id"]: n for n in world["nodes"]}
    edges = {(e["type"], e["src"], e["dst"], e.get("valid_from")): e for e in world["edges"]}
    man, rels = [], []
    for d in pick:
        p = tmp / f"{d['document_id']}.md"
        write_document(d | {"format": "md"}, p)
        man.append({"document_id": d["document_id"], "type": d["type"], "format": "md", "title": d["title"], "path": str(p), "facts": d["facts"]})
        for k in d["facts"]:
            e = edges[tuple(k)]

            def ref(n):
                t = n["label"]
                return E(t, n.get("name") or n.get("title") or n.get("description"), version=n.get("version") if t == "Policy" else None,
                         date=n.get("date"), aliases=n.get("aliases", [])[:1])
            rels.append(R(ref(nodes[e["src"]]), e["type"], ref(nodes[e["dst"]]), doc=d["document_id"], vf=e.get("valid_from")))
    return world, man, rels


def test_scoring_full_pipeline_is_perfect_and_name_only_is_not(setup):
    world, man, rels = setup
    full = evaluate_resolution(world, man, rels, resolve(rels, STAGES["+scoped_identity"]))
    assert full["pairwise_overall"]["f1"] == 1.0 and full["entities"]["over_merged_clusters"] == 0
    naive = evaluate_resolution(world, man, rels, resolve(rels, STAGES["exact"]))
    assert naive["pairwise_overall"]["f1"] < 1.0 and (naive["entities"]["over_merged_clusters"] or naive["entities"]["split_gold_entities"])


# ---------- edge aggregation / provenance
def test_edge_aggregation_merges_support_and_keeps_strictest_provenance():
    base = dict(src_cid="A", dst_cid="B", src_type="Employee", dst_type="Project")
    rels = [R(E("Employee", "x"), "WORKS_ON", E("Project", "y"), doc="D1", vf="2025-01-01", conf=0.8, access="internal", observed="2025-06-01") | base,
            R(E("Employee", "x"), "WORKS_ON", E("Project", "y"), doc="D2", vf=None, conf=1.0, access="confidential", observed="2026-12-09") | base,
            R(E("Employee", "x"), "WORKS_ON", E("Project", "y"), doc="D3", vf="2025-01-01", vt="2026-02-01", conf=0.9, access="public") | base]
    (e,) = aggregate_edges(rels)
    assert e["valid_from"] == "2025-01-01" and e["valid_to"] == "2026-02-01"      # undated statement joins the dated edge
    assert e["support_count"] == 3 and e["source_document_ids"] == ["D1", "D2", "D3"]
    assert e["confidence"] == 1.0 and e["access_level"] == "public"               # best score; most permissive supporting source
    assert e["first_observed"] == "2025-06-01" and e["last_observed"] == "2026-12-09"
