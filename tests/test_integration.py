import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.knowledge_graph.graph_builder import clear_graph, get_driver, load_world
from backend.knowledge_graph.schema import NODE_ID_PROPS, apply_schema
from data_generation.world_generator import build_world

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def driver():
    d = get_driver(test=True)  # throwaway instance; never the main database
    clear_graph(d)
    apply_schema(d)
    yield d
    d.close()


def test_load_matches_gold_and_is_idempotent(driver):
    w = build_world(42)
    load_world(driver, w)
    load_world(driver, w)  # idempotent
    with driver.session() as s:
        assert s.run("MATCH (n) RETURN count(n) AS c").single()["c"] == len(w["nodes"])
        assert s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"] == len(w["edges"])
        # constraints exist for every label
        n_constraints = s.run("SHOW CONSTRAINTS YIELD name RETURN count(name) AS c").single()["c"]
        assert n_constraints >= len(NODE_ID_PROPS)


def test_motivating_chain_query(driver):
    q = """MATCH (e:Employee)-[w:WORKS_ON]->(p:Project)-[:USES]->(t:Technology {name:'Payment Gateway'})
           -[:DEVELOPED_BY]->(:Team {name:'Hyderabad Engineering'})
           WHERE w.valid_to IS NULL RETURN count(*) AS c"""
    with driver.session() as s:
        assert s.run(q).single()["c"] >= 0  # query is valid; count depends on the seed


def test_vector_index_accepts_768_dim(driver):
    with driver.session() as s:
        s.run("MERGE (c:Chunk {chunk_id:'t1'}) SET c.embedding = $v", v=[0.1] * 768)
        r = s.run("CALL db.index.vector.queryNodes('chunk_embeddings', 1, $v) YIELD node RETURN node.chunk_id AS id",
                  v=[0.1] * 768).single()
        assert r["id"] == "t1"
        s.run("MATCH (c:Chunk {chunk_id:'t1'}) DETACH DELETE c")


def test_gemini_live():
    from backend.llm.gemini_client import GeminiClient

    class Out(BaseModel):
        team: str

    c = GeminiClient(cache_dir=".cache/it")
    assert c.structured("Extract the team: The Hyderabad team ships code.", Out).team


# ---------- week 3: ingestion into the throwaway test database
def _subset_manifest(tmp_path):
    m = json.loads(Path("datasets/raw/manifest.json").read_text())
    pick, seen = [], set()
    for d in m:  # one document per format, plus a confidential one
        if d["format"] not in seen:
            seen.add(d["format"])
            pick.append(d)
    have = {d["document_id"] for d in pick}
    pick += [d for d in m if d["access_level"] == "confidential" and d["document_id"] not in have][:2]
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(pick))
    return str(p), pick


def test_ingest_is_idempotent_and_searchable(driver, tmp_path):
    from backend.ingestion.ingestion_pipeline import ingest
    from backend.retrieval.vector_retriever import vector_search

    clear_graph(driver)
    apply_schema(driver)
    manifest, pick = _subset_manifest(tmp_path)
    first = ingest(driver, manifest)
    second = ingest(driver, manifest)  # idempotent
    assert first["documents"] == second["documents"] == len(pick)
    with driver.session() as s:
        assert s.run("MATCH (d:Document) RETURN count(d) AS c").single()["c"] == len(pick)
        assert s.run("MATCH (c:Chunk) RETURN count(c) AS c").single()["c"] == first["chunks"]
        assert s.run("MATCH (c:Chunk) WHERE c.embedding IS NULL RETURN count(c) AS c").single()["c"] == 0
        assert s.run("MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) RETURN count(*) AS c").single()["c"] == first["chunks"]
    # a query copied from a document's own content finds that document
    target = pick[0]
    res = vector_search(driver, target["title"], k=3, access_level="confidential")
    assert target["document_id"] in {r["document_id"] for r in res}


def test_access_and_tenant_filters_are_enforced_in_the_query(driver, tmp_path):
    from backend.ingestion.ingestion_pipeline import ingest
    from backend.retrieval.vector_retriever import vector_search

    clear_graph(driver)
    apply_schema(driver)
    manifest, pick = _subset_manifest(tmp_path)
    ingest(driver, manifest)
    conf = {d["document_id"] for d in pick if d["access_level"] == "confidential"}
    assert conf
    for q in ("security policy", "project report", "ownership"):
        internal = {r["document_id"] for r in vector_search(driver, q, k=50, access_level="internal")}
        assert not (internal & conf), "confidential chunk leaked to an internal user"
        full = {r["document_id"] for r in vector_search(driver, q, k=50, access_level="confidential")}
        assert full >= internal
    assert vector_search(driver, "project report", k=10, tenant_id="other-tenant", access_level="confidential") == []


# ---------- week 5: resolved graph written twice without clearing (MERGE idempotency)
def test_write_resolved_graph_is_idempotent_and_keeps_provenance(driver):
    from backend.knowledge_graph.entity_resolution import ResolverConfig, resolve
    from backend.knowledge_graph.graph_builder import clear_entity_layer, write_resolved_graph

    def E(t, n, **kw):
        return {"type": t, "name": n, "aliases": kw.get("aliases", []), "version": None, "date": None}

    def R(s, rel, d, doc, vf=None, access="internal"):
        return {"source": s, "relation": rel, "target": d, "valid_from": vf, "valid_to": None, "confidence": 1.0, "evidence": "q",
                "source_chunk_id": f"{doc}_C00", "source_document_id": doc, "observed_at": "2026-12-09",
                "extraction_method": "llm:m", "tenant_id": "acme", "access_level": access, "created_at": "t", "updated_at": "t"}

    rels = [R(E("Employee", "Rahul Singh"), "WORKS_ON", E("Project", "Banking Application", aliases=["BA-101"]), "D1", vf="2025-01-01"),
            R(E("Employee", "Rahul Singh"), "WORKS_ON", E("Project", "BA-101"), "D2"),
            R(E("Team", "Pune Platform"), "OWNS", E("Project", "BA-101"), "D3", access="confidential")]
    res = resolve(rels, ResolverConfig(embedding=False, llm=False))
    clear_entity_layer(driver)
    first = write_resolved_graph(driver, res)
    write_resolved_graph(driver, res)
    with driver.session() as s:
        assert s.run("MATCH (n) WHERE n:Employee OR n:Project OR n:Team RETURN count(n) AS c").single()["c"] == 3 == first["nodes"]
        assert s.run("MATCH ()-[r:WORKS_ON]->() RETURN count(r) AS c").single()["c"] == 1  # two chunks, one merged edge
        e = s.run("MATCH ()-[r:WORKS_ON]->() RETURN r").single()["r"]
        assert e["support_count"] == 2 and e["valid_from"] == "2025-01-01" and e["source_document_ids"] == ["D1", "D2"]
        assert s.run("MATCH (p:Project) RETURN p.name AS n, p.aliases AS a").single().data() == {"n": "Banking Application", "a": ["BA-101"]}
        assert s.run("MATCH ()-[r:OWNS]->() RETURN r.access_level AS a").single()["a"] == "confidential"
    clear_entity_layer(driver)


# ---------- week 6: graph retrieval enforces tenant / access / validity inside Cypher
def test_graph_search_filters_access_dates_and_follows_hops(driver):
    from backend.knowledge_graph.graph_builder import clear_entity_layer
    from backend.retrieval.graph_retriever import EntityLinker, graph_search

    clear_entity_layer(driver)
    with driver.session() as s:
        s.run("""
          CREATE (t:Technology {technology_id:'T1', name:'Neo4j', aliases:[], tenant_id:'acme', access_level:'public'})
          CREATE (p1:Project {project_id:'P1', name:'Alpha', aliases:['AL-1'], tenant_id:'acme', access_level:'internal'})
          CREATE (p2:Project {project_id:'P2', name:'Beta', aliases:[], tenant_id:'acme', access_level:'confidential'})
          CREATE (e1:Employee {employee_id:'E1', name:'Asha Rao', aliases:[], tenant_id:'acme', access_level:'internal'})
          CREATE (e2:Employee {employee_id:'E2', name:'Ben Das', aliases:[], tenant_id:'acme', access_level:'internal'})
          CREATE (p1)-[:USES {tenant_id:'acme', access_level:'internal', vf_key:'', confidence:1.0, source_document_ids:['D1'], source_chunk_ids:['D1_C00']}]->(t)
          CREATE (p2)-[:USES {tenant_id:'acme', access_level:'confidential', vf_key:'', confidence:1.0, source_document_ids:['D2'], source_chunk_ids:['D2_C00']}]->(t)
          CREATE (e1)-[:WORKS_ON {tenant_id:'acme', access_level:'internal', valid_from:'2025-01-01', vf_key:'2025-01-01', confidence:1.0, source_document_ids:['D1'], source_chunk_ids:['D1_C00']}]->(p1)
          CREATE (e2)-[:WORKS_ON {tenant_id:'acme', access_level:'internal', valid_from:'2026-06-01', vf_key:'2026-06-01', confidence:1.0, source_document_ids:['D1'], source_chunk_ids:['D1_C00']}]->(p1)
        """)
    lk = EntityLinker(driver)
    q = "Which employees currently work on projects that use Neo4j?"
    internal = graph_search(driver, lk, q, access_level="internal")
    pairs = {(f["src"]["name"], f["relation"], f["dst"]["name"]) for f in internal["facts"]}
    assert ("Alpha", "USES", "Neo4j") in pairs and ("Asha Rao", "WORKS_ON", "Alpha") in pairs and ("Ben Das", "WORKS_ON", "Alpha") in pairs
    assert not any("Beta" in (a, c) for a, _, c in pairs), "confidential project leaked to an internal user"
    full = graph_search(driver, lk, q, access_level="confidential")
    assert any("Beta" in (f["src"]["name"], f["dst"]["name"]) for f in full["facts"])
    # validity: as of 2026-01-01 only the earlier assignment holds
    past = graph_search(driver, lk, "Which employees worked on projects that use Neo4j on 2026-01-01?", access_level="internal")
    names = {f["src"]["name"] for f in past["facts"] if f["relation"] == "WORKS_ON"}
    assert names == {"Asha Rao"}
    assert graph_search(driver, lk, q, tenant_id="other-tenant")["facts"] == []
    clear_entity_layer(driver)


# ---------- week 7: workflow over the real retrievers (test DB), fake LLM
def test_workflow_with_real_retrievers_never_cites_confidential_docs_to_internal_users(driver, tmp_path):
    from backend.generation.answer_generator import AnswerOut
    from backend.ingestion.ingestion_pipeline import ingest
    from backend.orchestration.nodes import DbRetrievers
    from backend.orchestration.workflow import build_workflow, run_workflow

    clear_graph(driver)
    apply_schema(driver)
    manifest, pick = _subset_manifest(tmp_path)
    ingest(driver, manifest)
    conf = {d["document_id"] for d in pick if d["access_level"] == "confidential"}
    assert conf

    class LLM:  # cites everything it is shown
        def structured(self, prompt, schema, model=None):
            import re
            return AnswerOut(items=["x"], citations=re.findall(r"\[(C\d+)\]", prompt))

    app = build_workflow(DbRetrievers(driver), LLM(), "m")
    internal = {"user_id": "u", "tenant_id": "acme", "access_level": "internal"}
    res = run_workflow(app, "project report security policy ownership", internal, "vector")
    assert res["citations"], "expected some visible evidence"
    assert not ({c["document_id"] for c in res["citations"]} & conf)
    full = run_workflow(app, "project report security policy ownership", {**internal, "access_level": "confidential"}, "vector")
    assert len(full["citations"]) >= len(res["citations"])
    other = run_workflow(app, "project report", {**internal, "tenant_id": "other"}, "vector")
    assert other["citations"] == [] and other["llm_calls"] == 0  # nothing visible: no LLM call at all


# ---------- week 9: evidence-guided expansion and inferred ends (test DB)
def test_guided_expansion_prunes_backtracking_and_inferred_ends(driver):
    from backend.knowledge_graph.graph_builder import clear_entity_layer
    from backend.retrieval.aeg import AEGConfig, Guide
    from backend.retrieval.graph_retriever import EntityLinker, graph_search

    clear_entity_layer(driver)
    props = "tenant_id:'acme', access_level:'internal', confidence:1.0, source_document_ids:['D1'], source_chunk_ids:['D1_C00'], support_count:1"
    with driver.session() as s:
        s.run(f"""
          CREATE (t:Technology {{technology_id:'T1', name:'Neo4j', aliases:[], tenant_id:'acme', access_level:'internal'}})
          CREATE (r:Technology {{technology_id:'T2', name:'Redis', aliases:[], tenant_id:'acme', access_level:'internal'}})
          CREATE (p:Project {{project_id:'P1', name:'Alpha', aliases:[], tenant_id:'acme', access_level:'internal'}})
          CREATE (a:Employee {{employee_id:'E1', name:'Asha Rao', aliases:[], tenant_id:'acme', access_level:'internal'}})
          CREATE (b:Employee {{employee_id:'E2', name:'Ben Das', aliases:[], tenant_id:'acme', access_level:'internal'}})
          CREATE (p)-[:USES {{{props}, vf_key:'', first_observed:'2026-12-09', last_observed:'2026-12-09'}}]->(t)
          CREATE (p)-[:USES {{{props}, vf_key:'', first_observed:'2026-12-09', last_observed:'2026-12-09'}}]->(r)
          CREATE (a)-[:WORKS_ON {{{props}, valid_from:'2025-01-01', vf_key:'2025-01-01', first_observed:'2025-02-01', last_observed:'2026-12-09'}}]->(p)
          CREATE (b)-[:WORKS_ON {{{props}, valid_from:'2025-01-01', vf_key:'2025-01-01', first_observed:'2025-02-01', last_observed:'2025-06-01'}}]->(p)
        """)
    lk = EntityLinker(driver)
    q = "Which employees work on projects that use Neo4j?"
    plain = {(f["src"]["name"], f["dst"]["name"]) for f in graph_search(driver, lk, q)["facts"]}
    assert ("Alpha", "Redis") in plain  # unguided traversal wanders back out along USES
    guided = graph_search(driver, lk, q, guide=Guide(driver, AEGConfig(tau=0.2), q))
    pairs = {(f["src"]["name"], f["dst"]["name"]) for f in guided["facts"]}
    assert ("Alpha", "Neo4j") in pairs and ("Asha Rao", "Alpha") in pairs and ("Alpha", "Redis") not in pairs
    assert all("score" in f and 0 <= f["score"] <= 1 for f in guided["facts"])
    # Ben Das was last confirmed 2025-06-01 and later documents omit him: gone by 2026-01-01, present before
    later = {f["src"]["name"] for f in graph_search(driver, lk, "Which employees worked on Alpha on 2026-01-01?")["facts"]}
    earlier = {f["src"]["name"] for f in graph_search(driver, lk, "Which employees worked on Alpha on 2025-05-01?")["facts"]}
    assert later == {"Asha Rao"} and earlier == {"Asha Rao", "Ben Das"}
    clear_entity_layer(driver)
