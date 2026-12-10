"""Graph-only retrieval: entity linking + relation-guided bounded traversal over Neo4j.

1. Link entities named in the question (exact name / alias match, longest match wins).
2. Guess which relationship types matter from keywords ("own", "use", "polic"...).
3. Breadth-first traversal from the linked entities over those relationship types, at most
   `max_hops` hops, with tenant / access / validity-date filters applied inside Cypher.
Nothing is returned that the user's access level may not see.
"""
import re
import time
from dataclasses import dataclass

from backend.config import settings
from backend.retrieval.vector_retriever import RANK

LINK_LABELS = ["Employee", "Department", "Team", "Project", "Technology", "System", "Policy", "Vendor"]
ENTITY_LABELS = LINK_LABELS + ["Meeting", "Decision", "Requirement", "Risk"]
ALL_RELS = ["WORKS_IN", "MEMBER_OF", "WORKS_ON", "MANAGES", "REPORTS_TO", "OWNS", "PART_OF", "USES", "DEPENDS_ON",
            "GOVERNED_BY", "HAS_REQUIREMENT", "HAS_RISK", "DISCUSSED_IN", "DEVELOPED_BY", "PRODUCED", "AFFECTS",
            "INFLUENCED_BY", "SUPERSEDES", "PROVIDES"]

HINTS = [  # (pattern, relationship types, hint group)
    (r"\bown(s|ed|ers?|ership)?\b", ["OWNS"], "own"),
    (r"\bmanag(e|es|ed|er|ers|ing)\b", ["MANAGES"], "manage"),
    (r"\bwork(s|ed|ing)?\s+on\b|\bassigned\b|\bteam size\b", ["WORKS_ON"], "workon"),
    (r"\bwork(s|ed|ing)?\s+in\b|\bdepartment\b", ["WORKS_IN", "PART_OF"], "dept"),
    (r"\bmember(s)?\b", ["MEMBER_OF"], "member"),
    (r"\b(use|uses|used|using)\b|\btechnolog", ["USES"], "use"),
    (r"\bpolic|\bgovern|\bstandard", ["GOVERNED_BY"], "govern"),
    (r"\bdepend", ["DEPENDS_ON"], "depend"),
    (r"\bdecision", ["PRODUCED", "AFFECTS", "INFLUENCED_BY"], "decision"),
    (r"\binfluenc", ["INFLUENCED_BY"], "influence"),
    (r"\baffect", ["AFFECTS"], "affect"),
    (r"\bmeeting|\bdiscuss", ["DISCUSSED_IN", "PRODUCED"], "meeting"),
    (r"\brequirement", ["HAS_REQUIREMENT"], "req"),
    (r"\brisk", ["HAS_RISK"], "risk"),
    (r"\bdevelop", ["DEVELOPED_BY"], "develop"),
    (r"\breport(s)?\s+to\b", ["REPORTS_TO"], "reports"),
    (r"\bvendor|\bprovid", ["PROVIDES"], "vendor"),
    (r"\bsupersed", ["SUPERSEDES"], "supersede"),
]
# Relationships that can end (assignments, usage, membership, ownership). Event-like ones (meetings, decisions) cannot.
TIME_VARYING = {"WORKS_ON", "USES", "MEMBER_OF", "MANAGES", "OWNS"}
ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def relation_hints(question: str) -> tuple[list[str], int]:
    """Relationship types suggested by the wording, and how many hops to allow."""
    q = norm_q(question)
    types, groups = [], set()
    for pat, rels, group in HINTS:
        if re.search(pat, q):
            groups.add(group)
            types += [r for r in rels if r not in types]
    if not types:
        return ALL_RELS, 1
    return types, max(1, min(settings.graph_max_hops, len(groups)))


def question_date(question: str) -> str:
    m = ISO_DATE.search(question)
    return m.group(1) if m else settings.today


@dataclass
class LinkedEntity:
    eid: str
    label: str
    name: str
    surface: str = ""  # the text in the question that matched (lower-cased)


class EntityLinker:
    def __init__(self, driver):
        self.driver = driver
        with driver.session() as s:
            rows = s.run("MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) AND NOT n:Document AND NOT n:Chunk "
                         "RETURN elementId(n) AS eid, labels(n)[0] AS label, coalesce(n.name, n.title) AS name, "
                         "coalesce(n.aliases, []) AS aliases, n.access_level AS access, n.tenant_id AS tenant",
                         labels=LINK_LABELS).data()
        self.nodes = {r["eid"]: r for r in rows}
        self.surfaces: dict[str, list[str]] = {}
        for r in rows:
            for s_ in [r["name"], *r["aliases"]]:
                if s_ and len(s_) >= 3:
                    self.surfaces.setdefault(norm_q(s_), []).append(r["eid"])
        self.pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(self.surfaces, key=len, reverse=True)) + r")(?!\w)")

    def link(self, question: str, tenant_id: str = "acme", access_level: str = "internal") -> list[LinkedEntity]:
        out, seen = [], set()
        for m in self.pattern.finditer(norm_q(question)):
            for eid in self.surfaces[m.group(1)]:
                n = self.nodes[eid]
                if eid in seen or n["tenant"] != tenant_id or RANK[n["access"]] > RANK[access_level]:
                    continue
                seen.add(eid)
                out.append(LinkedEntity(eid, n["label"], n["name"], m.group(1)))
        return out


EXPAND = """
MATCH (a)-[r]-(b)
WHERE elementId(a) IN $frontier AND type(r) IN $types AND NOT b:Chunk AND NOT b:Document
  AND r.tenant_id = $tenant AND b.tenant_id = $tenant
  AND (CASE r.access_level WHEN 'public' THEN 0 WHEN 'internal' THEN 1 ELSE 2 END) <= $max_rank
  AND (CASE b.access_level WHEN 'public' THEN 0 WHEN 'internal' THEN 1 ELSE 2 END) <= $max_rank
  AND (r.valid_from IS NULL OR r.valid_from <= $as_of) AND (r.valid_to IS NULL OR r.valid_to > $as_of)
WITH a, r, b, startNode(r) = a AS outgoing
RETURN elementId(a) AS a_id, elementId(b) AS b_id, type(r) AS rel, outgoing,
       labels(a)[0] AS a_label, coalesce(a.name, a.title, a.description) AS a_name, a.date AS a_date, a.version AS a_ver,
       labels(b)[0] AS b_label, coalesce(b.name, b.title, b.description) AS b_name, b.date AS b_date, b.version AS b_ver,
       r.valid_from AS valid_from, r.valid_to AS valid_to, r.confidence AS confidence,
       r.first_observed AS first_obs, r.last_observed AS last_obs, r.support_count AS support,
       reduce(m = '', v IN [(a)-[x]-() WHERE type(x) = type(r) AND x.last_observed IS NOT NULL | x.last_observed] |
              CASE WHEN v > m THEN v ELSE m END) AS a_latest,
       r.source_document_ids AS docs, r.source_chunk_ids AS chunks, r.access_level AS access
"""


def inferred_ended(r: dict, as_of: str) -> bool:
    """Most documents never state that a relationship ended. But if a later document about the same entity lists
    other relationships of this type and omits this one, it was last confirmed at `last_obs` and has since ended.
    Used only when no explicit valid_to exists and the as-of date is after the last confirmation."""
    last, latest = r.get("last_obs"), r.get("a_latest")
    return bool(r["rel"] in TIME_VARYING and r["valid_to"] is None and last and latest and last < latest and as_of > last)


def graph_search(driver, linker: EntityLinker, question: str, tenant_id: str = "acme", access_level: str = "internal",
                 max_hops: int | None = None, max_facts: int | None = None, infer_ends: bool = True,
                 guide=None) -> dict:
    t0 = time.time()
    max_facts = max_facts or settings.graph_max_facts
    types, hops = relation_hints(question)
    hops = max_hops or hops
    as_of = question_date(question)
    linked = linker.link(question, tenant_id, access_level)
    frontier = {e.eid for e in linked}
    seen_nodes, facts, queries, dropped = set(frontier), {}, 0, 0
    for hop in range(1, hops + 1):
        if not frontier:
            break
        with driver.session() as s:
            rows = s.run(EXPAND, frontier=list(frontier), types=types, tenant=tenant_id, max_rank=RANK[access_level],
                         as_of=as_of).data()
        queries += 1
        nxt, new = set(), {}
        for r in rows:
            if infer_ends and inferred_ended(r, as_of):
                dropped += 1
                continue
            src, dst = ((r["a_id"], r["b_id"]) if r["outgoing"] else (r["b_id"], r["a_id"]))
            key = (r["rel"], src, dst, r["valid_from"])
            if key in facts or key in new:
                continue
            a, b = (("a", "b") if r["outgoing"] else ("b", "a"))
            new[key] = {"hop": hop, "_a": r["a_id"], "_b": r["b_id"], "_out": r["outgoing"], "support": r["support"] or 1,
                          "last_observed": r["last_obs"], "relation": r["rel"], "valid_from": r["valid_from"], "valid_to": r["valid_to"],
                          "confidence": r["confidence"], "source_document_ids": r["docs"] or [],
                          "source_chunk_ids": r["chunks"] or [], "access_level": r["access"],
                          "src": {"label": r[f"{a}_label"], "name": r[f"{a}_name"], "date": r[f"{a}_date"], "version": r[f"{a}_ver"]},
                          "dst": {"label": r[f"{b}_label"], "name": r[f"{b}_name"], "date": r[f"{b}_date"], "version": r[f"{b}_ver"]}}
        if guide:  # evidence-guided expansion: keep only the facts worth expanding from
            keep = set(map(id, guide(list(new.values()), hop, question, as_of, tenant_id, access_level)))
            new = {k: f for k, f in new.items() if id(f) in keep}
        facts.update(new)
        nxt = {f["_b"] for f in new.values() if f["_b"] not in seen_nodes}
        seen_nodes |= nxt
        frontier = nxt
    ranked = sorted(facts.values(), key=lambda f: (-f["score"] if "score" in f else 0, f["hop"], -(f["confidence"] or 0),
                                                    f["relation"], f["src"]["name"], f["dst"]["name"]))
    kept = ranked[:max_facts]
    for i, f in enumerate(kept, 1):
        f["fact_id"] = f"G{i}"
    aliases = [(e.surface, e.label, e.name) for e in linked if e.surface and e.surface != norm_q(e.name)]
    return {"facts": kept, "linked": [(e.label, e.name) for e in linked], "aliases": aliases, "relation_types": types, "hops": hops,
            "as_of": as_of, "inferred_ended": dropped, "truncated": len(ranked) - len(kept), "graph_queries": queries,
            "latency_s": round(time.time() - t0, 4)}
