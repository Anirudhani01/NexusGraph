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
