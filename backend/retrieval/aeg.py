"""AEG-GraphRAG (B5): adaptive routing + evidence-guided graph expansion + scored fusion.

Graph traversal is guided hop by hop. Every candidate fact e gets

    S(e) = alpha*V(e) + beta*G(e) + gamma*C(e) + delta*T(e)

  V  vector relevance: cosine between the question and the fact's source chunks (local BGE embeddings)
  G  path relevance: mean over the path of w_i * r_i  (w = edge confidence, r = 1 if the relation matches the
     question's wording else RELATED_FLOOR; 0 when the path doubles back along the same relation)
  C  evidence confidence: edge confidence, raised by how many chunks support it
  T  temporal fit: whether the fact was confirmed at or after the as-of date

Only facts with S >= tau are expanded further and kept, ordered by S. For hybrid questions the chunks are those that
back the kept facts. Each component can be switched off for the ablations.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from backend.config import settings
from backend.ingestion.embeddings import embed_query
from backend.retrieval.baselines import Evidence, GraphOnly, VectorRAG
from backend.retrieval.graph_retriever import EntityLinker, graph_search, relation_hints
from backend.retrieval.vector_retriever import vector_search

RELATED_FLOOR = 0.3


@dataclass
class AEGConfig:
    alpha: float = 0.20   # vector relevance
    beta: float = 0.50    # graph path relevance
    gamma: float = 0.10   # evidence confidence
    delta: float = 0.20   # temporal
    tau: float = 0.72     # keep facts with S >= tau
    candidates: int = 150  # facts considered before the final cut
    final_facts: int = 40
    fused_chunks: int = 5  # chunks kept after fusion (hybrid route)
    pool_k: int = 8        # vector candidates entering fusion
    support_bonus: float = 0.05
    adaptive: bool = True
    expansion: bool = True   # guided expansion + threshold; off = plain traversal, hop-ordered
    rerank: bool = True      # order by S(e); off = hop order
    temporal: bool = True    # as-of inference and the T term
    flags: dict = field(default_factory=dict)


def cosine(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


class Guide:
    """Scores facts per hop and keeps the ones worth expanding. Holds the question embedding and chunk vector cache."""

    def __init__(self, driver, cfg: AEGConfig, question: str):
        self.driver, self.cfg, self.q = driver, cfg, question
        self.qvec = embed_query(question)
        self.types, _ = relation_hints(question)
        self.hinted = set(self.types)
        self.vecs: dict[str, list[float]] = {}
        self.kept_by_node: dict[str, list[dict]] = {}  # far node id -> kept facts that end there (path parents)
        self.scored = 0

    def _load(self, chunk_ids):
        need = [c for c in chunk_ids if c not in self.vecs]
        if need:
            with self.driver.session() as s:
                for r in s.run("MATCH (c:Chunk) WHERE c.chunk_id IN $ids RETURN c.chunk_id AS id, c.embedding AS v", ids=need):
                    self.vecs[r["id"]] = r["v"]

    def components(self, f: dict, as_of: str) -> dict:
        cfg = self.cfg
        chunk_ids = f["source_chunk_ids"][:6]
        self._load(chunk_ids)
        sims = [cosine(self.qvec, self.vecs[c]) for c in chunk_ids if c in self.vecs]
        v = min(1.0, max(0.0, (max(sims) - 0.3) / 0.4)) if sims else 0.0
        # path relevance: this edge, plus the best parent path that reaches its anchor node
        conf = f["confidence"] or 0.5
        parents = self.kept_by_node.get(f["_a"], [])
        backtrack = any(p["relation"] == f["relation"] and p["_out"] != f["_out"] for p in parents)
        r = 0.0 if backtrack else (1.0 if f["relation"] in self.hinted else RELATED_FLOOR)
        edge = conf * r
        g = edge if not parents else (max(p["_path_sum"] for p in parents) + edge) / f["hop"]
        c = conf * (0.7 + 0.3 * min(f["support"], 4) / 4)
        if not cfg.temporal:
            t = 1.0
        elif f["valid_to"]:
            t = 1.0  # explicitly bounded and already filtered to hold at the as-of date
        elif f["last_observed"] and f["last_observed"] >= as_of:
            t = 1.0
        else:
            t = 0.6 if f["valid_from"] else 0.5
        s = cfg.alpha * v + cfg.beta * g + cfg.gamma * c + cfg.delta * t
        return {"V": v, "G": g, "C": c, "T": t, "S": s, "path_sum": g * f["hop"], "backtrack": backtrack}

    def __call__(self, new: list[dict], hop: int, question, as_of, tenant, access) -> list[dict]:
        keep = []
        for f in new:
            comp = self.components(f, as_of)
            f["score"], f["components"], f["_path_sum"] = comp["S"], comp, comp["path_sum"]
            self.scored += 1
            if comp["S"] >= self.cfg.tau and not comp["backtrack"]:  # doubling back along a relation is never expansion
                keep.append(f)
        for f in keep:
            self.kept_by_node.setdefault(f["_b"], []).append(f)
        return keep


class AEGGraphRAG:
    name = "B5"

    def __init__(self, driver, classifier=None, cfg: AEGConfig | None = None):
        from backend.orchestration.query_analyzer import RuleClassifier
        self.driver, self.cfg = driver, cfg or AEGConfig()
        self.linker = EntityLinker(driver)
        self.classifier = classifier or RuleClassifier()
        self.vector = VectorRAG(driver)
        self.graph = GraphOnly(driver)

    def _support_chunks(self, facts: list[dict], q: dict) -> list[dict]:
        """Chunks that back the kept facts, with their similarity to the question."""
        ids = list(dict.fromkeys(c for f in facts[:15] for c in f["source_chunk_ids"][:3]))
        if not ids:
            return []
        qvec = embed_query(q["question"])
        with self.driver.session() as s:
            rows = s.run("MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) WHERE c.chunk_id IN $ids AND c.tenant_id = $t "
                         "RETURN c.chunk_id AS chunk_id, c.text AS text, c.section AS section, c.page AS page, c.embedding AS v, "
                         "d.document_id AS document_id, d.title AS title, d.date AS date", ids=ids, t="acme").data()
        for r in rows:
            r["score"] = cosine(qvec, r.pop("v"))
        rows.sort(key=lambda r: -r["score"])
        return rows

    def _fuse_chunks(self, facts, q, cfg) -> list[dict]:
        """Evidence fusion: pool vector-nearest chunks with chunks that back the kept facts, de-duplicate, rank by
        similarity (plus a bonus for backing a kept fact) and keep the best few."""
        pool = {r["chunk_id"]: {**r, "backs": False} for r in vector_search(self.driver, q["question"], k=cfg.pool_k,
                                                                           access_level=q["user_access"])}
        for r in self._support_chunks(facts, q):
            pool.setdefault(r["chunk_id"], {**r, "backs": True})["backs"] = True
        ranked = sorted(pool.values(), key=lambda r: -(r["score"] + (cfg.support_bonus if r["backs"] else 0)))
        return [{"eid": f"C{i}", **{k: v for k, v in r.items() if k != "backs"}} for i, r in enumerate(ranked[:cfg.fused_chunks], 1)]

    def retrieve(self, q: dict) -> Evidence:
        from backend.orchestration.query_analyzer import route
        t0, cfg = time.time(), self.cfg
        analysis = self.classifier.classify(q["question"])
        n_linked = len(self.linker.link(q["question"], access_level=q["user_access"]))
        strategy = route(analysis, n_linked) if cfg.adaptive else "hybrid"
        if strategy == "vector":
            ev = self.vector.retrieve(q)
            ev.system = self.name
            ev.meta |= {"strategy": strategy, "query_type": analysis.query_type, "graph_queries": 0, "latency_s": round(time.time() - t0, 4)}
            return ev
        guide = Guide(self.driver, cfg, q["question"]) if cfg.expansion else None
        g = graph_search(self.driver, self.linker, q["question"], access_level=q["user_access"],
                         max_facts=cfg.candidates if guide else (cfg.final_facts if strategy == "hybrid" else settings.graph_max_facts),
                         infer_ends=cfg.temporal, guide=guide)
        facts = g["facts"]
        if guide and not cfg.rerank:
            facts = sorted(facts, key=lambda f: f["hop"])
        facts = facts[:cfg.final_facts] if guide else facts
        for i, f in enumerate(facts, 1):
            f["fact_id"] = f"G{i}"
        chunks = self._fuse_chunks(facts, q, cfg) if strategy == "hybrid" else []
        meta = {"strategy": strategy, "query_type": analysis.query_type, "linked": g["linked"], "aliases": g["aliases"],
                "relation_types": g["relation_types"], "hops": g["hops"], "truncated": g["truncated"],
                "graph_queries": g["graph_queries"], "vector_queries": 0, "latency_s": round(time.time() - t0, 4)}
        return Evidence(self.name, chunks=chunks, facts=facts, meta=meta)
