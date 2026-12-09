"""B1 (vector-only RAG) and B2 (graph-only retrieval). Both return the same Evidence shape."""
import time
from dataclasses import dataclass, field

from backend.config import settings
from backend.retrieval.graph_retriever import EntityLinker, graph_search
from backend.retrieval.vector_retriever import vector_search


@dataclass
class Evidence:
    system: str
    chunks: list[dict] = field(default_factory=list)  # {"eid": "C1", chunk_id, document_id, title, date, text}
    facts: list[dict] = field(default_factory=list)   # {"fact_id": "G1", ...}
    meta: dict = field(default_factory=dict)


class VectorRAG:
    name = "B1"

    def __init__(self, driver, k: int | None = None):
        self.driver, self.k = driver, k or settings.retrieval_k

    def retrieve(self, q: dict) -> Evidence:
        t0 = time.time()
        rows = vector_search(self.driver, q["question"], k=self.k, access_level=q["user_access"])
        chunks = [{"eid": f"C{i}", **r} for i, r in enumerate(rows, 1)]
        return Evidence(self.name, chunks=chunks, meta={"latency_s": round(time.time() - t0, 4), "graph_queries": 0, "vector_queries": 1})


class GraphOnly:
    name = "B2"

    def __init__(self, driver):
        self.driver = driver
        self.linker = EntityLinker(driver)

    def retrieve(self, q: dict) -> Evidence:
        r = graph_search(self.driver, self.linker, q["question"], access_level=q["user_access"])
        meta = {k: r[k] for k in ("linked", "aliases", "relation_types", "hops", "as_of", "truncated", "graph_queries", "latency_s")}
        return Evidence(self.name, facts=r["facts"], meta=meta | {"vector_queries": 0})


class HybridRAG:
    """B3: always run vector AND graph retrieval and concatenate (no adaptivity, no evidence guidance)."""
    name = "B3"

    def __init__(self, driver, linker: EntityLinker | None = None, k: int | None = None, max_facts: int | None = None):
        self.driver = driver
        self.linker = linker or EntityLinker(driver)
        self.k, self.max_facts = k or settings.hybrid_chunks, max_facts or settings.hybrid_facts

    def retrieve(self, q: dict) -> Evidence:
        t0 = time.time()
        rows = vector_search(self.driver, q["question"], k=self.k, access_level=q["user_access"])
        g = graph_search(self.driver, self.linker, q["question"], access_level=q["user_access"], max_facts=self.max_facts)
        chunks = [{"eid": f"C{i}", **r} for i, r in enumerate(rows, 1)]
        meta = {"latency_s": round(time.time() - t0, 4), "graph_queries": g["graph_queries"], "vector_queries": 1,
                "linked": g["linked"], "aliases": g["aliases"], "relation_types": g["relation_types"], "hops": g["hops"], "truncated": g["truncated"]}
        return Evidence(self.name, chunks=chunks, facts=g["facts"], meta=meta)


class AdaptiveRAG:
    """B4: classify the question, then run only the retrieval it needs (vector, graph or hybrid)."""
    name = "B4"

    def __init__(self, driver, classifier=None):
        from backend.orchestration.query_analyzer import RuleClassifier
        self.driver = driver
        self.linker = EntityLinker(driver)
        self.classifier = classifier or RuleClassifier()
        self.systems = {"vector": VectorRAG(driver), "graph": GraphOnly(driver), "hybrid": HybridRAG(driver, self.linker)}

    def retrieve(self, q: dict) -> Evidence:
        from backend.orchestration.query_analyzer import route
        t0 = time.time()
        analysis = self.classifier.classify(q["question"])
        n_linked = len(self.linker.link(q["question"], access_level=q["user_access"]))
        strategy = route(analysis, n_linked)
        ev = self.systems[strategy].retrieve(q)
        ev.system = self.name
        ev.meta |= {"strategy": strategy, "query_type": analysis.query_type, "classifier": analysis.method,
                    "latency_s": round(time.time() - t0, 4)}
        ev.meta.setdefault("graph_queries", 0)
        return ev
