"""Entity resolution: turn extracted mentions into canonical entities.

Stages (each can be switched off for ablation):
  type_reconcile  a name labelled with two types is assigned its majority type
  exact           same type + normalised name -> same entity (always on)
  alias_merge     "Banking Application (BA-101)" asserts BA-101 and the name are the same project
  scoped          identity that depends on context: decisions by meeting, requirements/risks by
                  project, policies by version (unversioned mention -> latest version), meetings by date
  embedding       name embeddings propose merges; a merge needs supporting relationship context,
                  is vetoed if both names appear in one chunk, and ambiguous pairs go to an LLM judge

We never merge on name similarity alone.
"""
import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable

from pydantic import BaseModel

from backend.knowledge_graph.extraction_schema import ALLOWED_TRIPLES
from backend.knowledge_graph.normalization import is_code, strip, version_tuple

PREFIX = {"Employee": "EMP", "Department": "DEP", "Team": "TEAM", "Project": "PRJ", "Technology": "TECH",
          "System": "SYS", "Policy": "POL", "Meeting": "MTG", "Decision": "DEC", "Requirement": "REQ",
          "Risk": "RSK", "Vendor": "VEN"}
SCOPED = {"Requirement", "Risk", "Decision"}
EMBED_TYPES = {"Employee", "Team", "Department", "Technology", "System", "Vendor", "Project"}
STABLE_CONTEXT = {"Employee", "Team", "Department", "Technology", "System", "Policy", "Vendor"}


@dataclass
class ResolverConfig:
    type_reconcile: bool = True
    alias_merge: bool = True
    scoped: bool = True
    embedding: bool = True
    llm: bool = True
    emb_merge: float = 0.92   # name similarity needed to merge (together with context)
    emb_ask: float = 0.85     # similarity at which an ambiguous pair is sent to the LLM judge
    ctx_min: float = 0.2      # minimum relationship-context overlap (Jaccard)
    scoped_emb: float = 0.88  # near-duplicate descriptions inside one scope
    max_llm_calls: int = 30


STAGES = {
    "exact": ResolverConfig(False, False, False, False, False),
    "+type_reconcile": ResolverConfig(True, False, False, False, False),
    "+alias_merge": ResolverConfig(True, True, False, False, False),
    "+scoped_identity": ResolverConfig(True, True, True, False, False),
    "+embedding_context": ResolverConfig(True, True, True, True, False),
    "+llm_judge (full)": ResolverConfig(True, True, True, True, True),
}


class Verdict(BaseModel):
    same: bool
    reason: str


@dataclass
class Mention:
    mid: int
    rel_idx: int
    side: str
    type: str
    name: str
    aliases: list[str]
    version: str | None
    date: str | None
    doc: str
    chunk: str
    doc_date: str


@dataclass
class Cluster:
    cid: str
    type: str
    name: str
    aliases: list[str]
    props: dict
    mentions: list[int]
    chunks: set = field(default_factory=set)
    docs: set = field(default_factory=set)


@dataclass
class Resolution:
    clusters: dict[str, Cluster]
    mention_cluster: dict[int, str]
    relations: list[dict]  # extraction relations with src_cid / dst_cid
    stats: dict


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb, key=str)] = min(ra, rb, key=str)
            return True
        return False


def _display(label: str, raw: str) -> str:
    s = re.sub(r"\s+", " ", raw).strip()
    s = re.sub(r"^(the|a|an)\s+", "", s, flags=re.I)
    s = re.sub(r"[\s.;:,]+$", "", s)
    if label == "Team":
        s = re.sub(r"\s+team$", "", s, flags=re.I)
    if label == "Department":
        s = re.sub(r"\s+department$", "", s, flags=re.I)
    if label == "Policy":
        s = re.sub(r"\s+(v|version\s+)?\d+(\.\d+)+$", "", s, flags=re.I)
    if label in ("Requirement", "Risk"):
        s = re.sub(r"^to\s+", "", s, flags=re.I)
    return s


def _mentions(relations: list[dict]) -> list[Mention]:
    out = []
    for i, r in enumerate(relations):
        for side in ("source", "target"):
            e = r[side]
            out.append(Mention(2 * i + (side == "target"), i, side, e["type"], e["name"], list(e.get("aliases") or []),
                               e.get("version"), e.get("date"), r["source_document_id"], r["source_chunk_id"], r["observed_at"]))
    return out


def resolve(relations: list[dict], cfg: ResolverConfig | None = None,
            embed_fn: Callable[[list[str]], list[list[float]]] | None = None, judge=None) -> Resolution:
    """relations: extraction records (see provenance.provenance). judge: object with .structured(prompt, schema)."""
    cfg = cfg or ResolverConfig()
    stats = Counter()
    ms = _mentions(relations)

    # ---- 1. type reconciliation: one name, several types -> majority type
    if cfg.type_reconcile:
        by_name = defaultdict(lambda: defaultdict(list))
        for m in ms:
            if m.type not in SCOPED and m.type not in ("Meeting", "Policy"):
                by_name[strip(m.type, m.name)][m.type].append(m)
        for name, types in by_name.items():
            if len(types) > 1:
                ranked = sorted(types.items(), key=lambda kv: -len(kv[1]))
                if len(ranked[0][1]) > len(ranked[1][1]):
                    for t, items in ranked[1:]:
                        for m in items:
                            m.type = ranked[0][0]
                            stats["retyped_mentions"] += 1
    dropped = set()
    for i, r in enumerate(relations):
        s, t = ms[2 * i].type, ms[2 * i + 1].type
        if (s, r["relation"], t) not in ALLOWED_TRIPLES:
            dropped.add(i)
            stats["relations_dropped_after_retype"] += 1
    ms_live = [m for m in ms if m.rel_idx not in dropped]

    # ---- 2. keys: exact normalised identity, alias unions, scoped identity
    uf = _UF()
    policy_versions = defaultdict(set)
    for m in ms_live:
        if m.type == "Policy" and m.version:
            policy_versions[strip("Policy", m.name)].add(m.version)
    latest = {t: max(v, key=version_tuple) for t, v in policy_versions.items()}

    def meeting_key(m):
        d = m.date or m.doc_date if cfg.scoped else None
        return ("Meeting", strip("Meeting", m.name), d)

    doc_meeting = {}
    for m in ms_live:
        if m.type == "Meeting":
            doc_meeting.setdefault(m.doc, meeting_key(m))
    partner = {}  # mention id -> mention on the other side of its relation
    for i in range(len(relations)):
        partner[2 * i], partner[2 * i + 1] = ms[2 * i + 1], ms[2 * i]

    def plain_key(m):
        return (m.type, strip(m.type, m.name))

    key_of: dict[int, tuple] = {}
    for m in ms_live:
        if m.type in SCOPED:
            continue
        if m.type == "Meeting":
            k = meeting_key(m)
        elif m.type == "Policy" and cfg.scoped:
            title = strip("Policy", m.name)
            k = ("Policy", title, m.version or latest.get(title))
        else:
            k = plain_key(m)
        key_of[m.mid] = k
        uf.find(k)
        if cfg.alias_merge and m.type == "Project":
            for a in m.aliases:
                uf.union(k, ("Project", strip("Project", a)))
                stats["alias_unions_offered"] += 1
    for m in ms_live:  # scoped identity needs the resolved scope
        if m.type not in SCOPED:
            continue
        d = strip(m.type, m.name)
        if not cfg.scoped:
            k = (m.type, d)
        elif m.type == "Decision":
            k = ("Decision", d, doc_meeting.get(m.doc, ("doc", m.doc)))
        else:
            p = partner[m.mid]
            k = (m.type, d, uf.find(key_of[p.mid]) if p.mid in key_of else ("doc", m.doc))
        key_of[m.mid] = k
        uf.find(k)

    groups: dict[tuple, list[Mention]] = defaultdict(list)
    for m in ms_live:
        groups[uf.find(key_of[m.mid])].append(m)

    # ---- 3. embedding + context (+ LLM judge) merges between clusters of the same type
    cuf = _UF()
    for root in groups:
        cuf.find(root)
    if cfg.embedding and embed_fn is not None:
        _embedding_merges(groups, relations, ms, cuf, cfg, embed_fn, judge, stats)

    final: dict[tuple, list[Mention]] = defaultdict(list)
    for root, items in groups.items():
        final[cuf.find(root)].extend(items)

    # ---- 4. build canonical clusters
    clusters: dict[str, Cluster] = {}
    mention_cluster: dict[int, str] = {}
    for root, items in final.items():
        t = items[0].type
        cid = f"{PREFIX[t]}-" + hashlib.sha1("|".join(map(str, (t, root))).encode()).hexdigest()[:10]
        names = Counter(_display(t, m.name) for m in items)
        surface = Counter()
        for m in items:
            surface[_display(t, m.name)] += 1
            for a in m.aliases:
                surface[_display(t, a)] += 1
        non_code = {n: c for n, c in names.items() if not is_code(n)} or names
        canon = sorted(non_code.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))[0][0]
        props = {}
        if t == "Policy":
            props["version"] = root[2] if len(root) > 2 else None
        if t == "Meeting":
            props["date"] = root[2] if len(root) > 2 else None
        if t == "Technology":
            vs = Counter(m.version for m in items if m.version)
            props["version"] = vs.most_common(1)[0][0] if vs else None
        clusters[cid] = Cluster(cid, t, canon, sorted(n for n in surface if n != canon), props, [m.mid for m in items],
                                {m.chunk for m in items}, {m.doc for m in items})
        for m in items:
            mention_cluster[m.mid] = cid

    resolved = []
    for i, r in enumerate(relations):
        if i in dropped:
            continue
        s, t = mention_cluster[2 * i], mention_cluster[2 * i + 1]
        if s == t:
            stats["self_loops_dropped"] += 1
            continue
        resolved.append(r | {"src_cid": s, "dst_cid": t, "src_type": clusters[s].type, "dst_type": clusters[t].type})
    stats["mentions"] = len(ms_live)
    stats["entities"] = len(clusters)
    stats["relations_out"] = len(resolved)
    return Resolution(clusters, mention_cluster, resolved, dict(stats))


def _embedding_merges(groups, relations, ms, cuf, cfg, embed_fn, judge, stats):
    by_type = defaultdict(list)
    for root, items in groups.items():
        by_type[items[0].type].append(root)
    root_of_mention = {m.mid: root for root, items in groups.items() for m in items}
    # relationship context: (relation, side, partner root) for partners of stable types
    ctx = defaultdict(set)
    for i, r in enumerate(relations):
        a, b = ms[2 * i], ms[2 * i + 1]
        if a.mid in root_of_mention and b.mid in root_of_mention:
            if b.type in STABLE_CONTEXT:
                ctx[root_of_mention[a.mid]].add((r["relation"], "out", root_of_mention[b.mid]))
            if a.type in STABLE_CONTEXT:
                ctx[root_of_mention[b.mid]].add((r["relation"], "in", root_of_mention[a.mid]))
    chunks = {root: {m.chunk for m in items} for root, items in groups.items()}
    llm_calls = 0

    def label(root):
        items = groups[root]
        return Counter(_display(items[0].type, m.name) for m in items).most_common(1)[0][0]

    for t, roots in by_type.items():
        if t not in EMBED_TYPES | SCOPED or len(roots) < 2:
            continue
        vecs = embed_fn([label(r) for r in roots])
        for (i, a), (j, b) in combinations(enumerate(roots), 2):
            if cuf.find(a) == cuf.find(b):
                continue
            sim = sum(x * y for x, y in zip(vecs[i], vecs[j]))  # embeddings are L2-normalised
            if t in SCOPED:  # near-duplicate wording inside the same scope
                if sim >= cfg.scoped_emb and len(a) == 3 and len(b) == 3 and a[2] == b[2]:  # same scope only
                    if cuf.union(a, b):
                        stats["merges_scoped_embedding"] += 1
                continue
            if sim < cfg.emb_ask or chunks[a] & chunks[b]:  # co-occurrence in one chunk => different entities
                continue
            union = ctx[a] | ctx[b]
            jac = len(ctx[a] & ctx[b]) / len(union) if union else 0.0
            if sim >= cfg.emb_merge and jac >= cfg.ctx_min:
                if cuf.union(a, b):
                    stats["merges_embedding_context"] += 1
            elif cfg.llm and judge is not None and llm_calls < cfg.max_llm_calls:
                llm_calls += 1
                prompt = (f"Do these two mentions refer to the same real-world {t} in a company knowledge base?\n"
                          f"A: '{label(a)}' (also written: {sorted({n.name for n in groups[a]})[:4]}); relations: {sorted(map(str, ctx[a]))[:5]}\n"
                          f"B: '{label(b)}' (also written: {sorted({n.name for n in groups[b]})[:4]}); relations: {sorted(map(str, ctx[b]))[:5]}\n"
                          f"Name similarity {sim:.2f}. Say same=true only if clearly the same entity; different people or "
                          f"different items with similar names are NOT the same.")
                verdict = judge.structured(prompt, Verdict)
                stats["llm_judged"] += 1
                if verdict.same and cuf.union(a, b):
                    stats["merges_llm"] += 1
            else:
                stats["ambiguous_left_separate"] += 1
