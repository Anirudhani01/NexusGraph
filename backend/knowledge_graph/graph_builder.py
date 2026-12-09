"""Load nodes/edges into Neo4j idempotently.

Nodes MERGE on their unique id. Edges MERGE on (src, dst, type, valid_from) so a past
and a current assignment between the same pair stay as separate edges.
"""
from collections import defaultdict

from neo4j import GraphDatabase

from backend.config import settings
from backend.knowledge_graph.schema import NODE_ID_PROPS, REL_TYPES


def get_driver(test: bool = False):
    """Driver for the main database, or for the throwaway test instance (port 7688)."""
    uri = settings.neo4j_test_uri if test else settings.neo4j_uri
    return GraphDatabase.driver(uri, auth=(settings.neo4j_username, settings.neo4j_password))


def clear_graph(driver):
    with driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")


def load_nodes(driver, nodes: list[dict], batch: int = 500):
    by_label = defaultdict(list)
    for n in nodes:
        props = {k: v for k, v in n.items() if k not in ("label", "id")}
        by_label[n["label"]].append({"id": n["id"], "props": props})
    with driver.session() as s:
        for label, rows in by_label.items():
            idp = NODE_ID_PROPS[label]
            q = f"UNWIND $rows AS r MERGE (n:{label} {{{idp}: r.id}}) SET n += r.props"
            for i in range(0, len(rows), batch):
                s.run(q, rows=rows[i:i + batch])


def load_edges(driver, edges: list[dict], batch: int = 500):
    groups = defaultdict(list)
    for e in edges:
        assert e["type"] in REL_TYPES, f"unknown rel type {e['type']}"
        props = {k: v for k, v in e.items() if k not in ("type", "src_label", "src", "dst_label", "dst")}
        groups[(e["type"], e["src_label"], e["dst_label"])].append(
            {"src": e["src"], "dst": e["dst"], "vf": props.get("valid_from"), "props": props})
    with driver.session() as s:
        for (rtype, sl, dl), rows in groups.items():
            q = (f"UNWIND $rows AS r MATCH (a:{sl} {{{NODE_ID_PROPS[sl]}: r.src}}) "
                 f"MATCH (b:{dl} {{{NODE_ID_PROPS[dl]}: r.dst}}) "
                 f"MERGE (a)-[x:{rtype} {{valid_from: r.vf}}]->(b) SET x += r.props")
            for i in range(0, len(rows), batch):
                s.run(q, rows=rows[i:i + batch])


def load_world(driver, world: dict):
    load_nodes(driver, world["nodes"])
    load_edges(driver, world["edges"])


# ---------------------------------------------------------------- resolved (extracted) graph
ACCESS_RANK = {"public": 0, "internal": 1, "confidential": 2}
NAME_PROP = {"Policy": "title", "Meeting": "title", "Decision": "description", "Requirement": "description",
             "Risk": "description"}


def _min_access(levels):
    return min(levels, key=ACCESS_RANK.get)


def aggregate_edges(relations: list[dict]) -> list[dict]:
    """Merge relations with the same (type, src, dst, start date) from different chunks into one edge.

    Undated statements join the earliest dated edge between the same pair, otherwise stand alone.
    Evidence from every supporting chunk is kept; confidence is the best single-chunk score.
    """
    pairs = defaultdict(list)
    for r in relations:
        pairs[(r["relation"], r["src_cid"], r["dst_cid"])].append(r)
    out = []
    for (rtype, src, dst), recs in sorted(pairs.items()):
        starts = sorted({r["valid_from"] for r in recs if r["valid_from"]})
        buckets = defaultdict(list)
        for r in recs:
            buckets[r["valid_from"] or (starts[0] if starts else None)].append(r)
        for vf, rs in buckets.items():
            best = max(rs, key=lambda r: (r["confidence"], r["source_chunk_id"]))
            out.append({
                "type": rtype, "src": src, "dst": dst, "src_type": rs[0]["src_type"], "dst_type": rs[0]["dst_type"],
                "vf_key": vf or "", "valid_from": vf, "valid_to": next((r["valid_to"] for r in rs if r["valid_to"]), None),
                "confidence": best["confidence"], "evidence": best["evidence"], "support_count": len(rs),
                "source_chunk_id": best["source_chunk_id"], "source_document_id": best["source_document_id"],
                "source_chunk_ids": sorted({r["source_chunk_id"] for r in rs}),
                "source_document_ids": sorted({r["source_document_id"] for r in rs}),
                "first_observed": min(r["observed_at"] for r in rs), "last_observed": max(r["observed_at"] for r in rs),
                "extraction_method": best["extraction_method"], "tenant_id": best["tenant_id"],
                "access_level": _min_access([r["access_level"] for r in rs]),
                "created_at": best["created_at"], "updated_at": best["updated_at"],
            })
    return out


def clear_entity_layer(driver):
    """Remove extracted entities and their edges; Document/Chunk nodes (ingestion output) are kept."""
    with driver.session() as s:
        s.run("MATCH (n) WHERE NOT n:Document AND NOT n:Chunk DETACH DELETE n")


def write_resolved_graph(driver, res, batch: int = 500) -> dict:
    """Write canonical entities, aggregated edges and chunk MENTIONS edges. MERGE-based, so reruns add nothing new."""
    access = defaultdict(list)
    tenant = {}
    for r in res.relations:
        for cid in (r["src_cid"], r["dst_cid"]):
            access[cid].append(r["access_level"])
            tenant[cid] = r["tenant_id"]
    used = set(access)
    nodes = defaultdict(list)
    for cid in used:
        c = res.clusters[cid]
        props = {NAME_PROP.get(c.type, "name"): c.name, "aliases": c.aliases, "mention_count": len(c.mentions),
                 "tenant_id": tenant[cid], "access_level": _min_access(access[cid])} | {k: v for k, v in c.props.items() if v is not None}
        nodes[c.type].append({"id": cid, "props": props})
    edges = aggregate_edges(res.relations)
    by_group = defaultdict(list)
    for e in edges:
        by_group[(e["type"], e["src_type"], e["dst_type"])].append(e)
    mentions = defaultdict(list)
    for cid in used:
        for ch in res.clusters[cid].chunks:
            mentions[res.clusters[cid].type].append({"chunk": ch, "cid": cid})
    with driver.session() as s:
        for label, rows in nodes.items():
            idp = NODE_ID_PROPS[label]
            for i in range(0, len(rows), batch):
                s.run(f"UNWIND $rows AS r MERGE (n:{label} {{{idp}: r.id}}) SET n += r.props", rows=rows[i:i + batch])
        for (rtype, sl, dl), rows in by_group.items():
            q = (f"UNWIND $rows AS r MATCH (a:{sl} {{{NODE_ID_PROPS[sl]}: r.src}}) MATCH (b:{dl} {{{NODE_ID_PROPS[dl]}: r.dst}}) "
                 f"MERGE (a)-[x:{rtype} {{vf_key: r.vf_key}}]->(b) SET x += r.props")
            payload = [{"src": e["src"], "dst": e["dst"], "vf_key": e["vf_key"],
                        "props": {k: v for k, v in e.items() if k not in ("type", "src", "dst", "src_type", "dst_type")}} for e in rows]
            for i in range(0, len(payload), batch):
                s.run(q, rows=payload[i:i + batch])
        for label, rows in mentions.items():
            q = (f"UNWIND $rows AS r MATCH (c:Chunk {{chunk_id: r.chunk}}) MATCH (n:{label} {{{NODE_ID_PROPS[label]}: r.cid}}) "
                 f"MERGE (c)-[m:MENTIONS]->(n) SET m.tenant_id = c.tenant_id, m.access_level = c.access_level")
            for i in range(0, len(rows), batch):
                s.run(q, rows=rows[i:i + batch])
    return {"nodes": sum(len(v) for v in nodes.values()), "edges": len(edges),
            "mentions": sum(len(v) for v in mentions.values())}
