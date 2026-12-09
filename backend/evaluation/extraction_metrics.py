"""Score relation extraction against the gold facts each document states.

Entities are compared by canonical *name key* (a gold alias table is used for scoring only;
real entity resolution is built and evaluated separately). A relation is a true positive when
(source key, relation, target key) matches a gold fact of that document, regardless of dates;
dates are scored separately.
"""
import hashlib
import re
from collections import Counter, defaultdict


from backend.ingestion.document_parser import parse_document
from data_generation.world_index import WorldIndex, surfaces

VERSION_SUFFIX = re.compile(r"\s+(v|version\s+)?\d+(\.\d+)+$", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _strip(label: str, s: str) -> str:
    s = norm(s)
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s.;:,]+$", "", s)  # cosmetic: trailing punctuation
    if label == "Team":
        s = re.sub(r"\s+team$", "", s)
    if label == "Department":
        s = re.sub(r"\s+department$", "", s)
    if label == "Policy":
        s = VERSION_SUFFIX.sub("", s)
    return s


def is_prompt_dev(document_id: str) -> bool:
    """Fixed ~20% of documents used for prompt tuning; metrics are reported on the rest."""
    return int(hashlib.md5(document_id.encode()).hexdigest(), 16) % 5 == 0


def gold_key(node: dict) -> tuple:
    label = node["label"]
    if label == "Meeting":
        return (label, _strip(label, node["title"]), node["date"])
    if label in ("Decision", "Requirement", "Risk"):
        return (label, norm(node["description"]))
    if label == "Policy":
        return (label, _strip(label, node["title"]))
    return (label, _strip(label, node["name"]))


class Scorer:
    def __init__(self, world: dict):
        self.ix = WorldIndex(world)
        self.alias = {}
        for p in self.ix.by_label("Project"):
            for s in [p["name"], *p["aliases"]]:
                self.alias[norm(s)] = norm(p["name"])
        self.all_gold = {self._gold_triple(e) for e in world["edges"] if e["type"] not in ("HAS_CHUNK",)}

    def _gold_triple(self, e: dict) -> tuple:
        return (gold_key(self.ix.nodes[e["src"]]), e["type"], gold_key(self.ix.nodes[e["dst"]]))

    def ext_key(self, ref: dict) -> tuple:
        t = ref["type"]
        if t == "Meeting":
            return (t, _strip(t, ref["name"]), ref.get("date"))
        if t == "Project":
            for s in [ref["name"], *ref.get("aliases", [])]:
                if norm(s) in self.alias:
                    return (t, self.alias[norm(s)])
        return (t, _strip(t, ref["name"]))

    def ext_triple(self, r: dict) -> tuple:
        return (self.ext_key(r["source"]), r["relation"], self.ext_key(r["target"]))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def evaluate(world: dict, manifest: list[dict], by_doc: dict[str, list[dict]], max_examples: int = 12) -> dict:
    sc = Scorer(world)
    tot = Counter()
    by_rel, by_type, by_fmt = (defaultdict(Counter) for _ in range(3))
    ent = Counter()
    temporal = Counter()
    examples = {"false_positive": [], "false_negative": []}
    fp_kind = Counter()
    docs_scored = 0
    for d in manifest:
        did = d["document_id"]
        if did not in by_doc:
            continue
        docs_scored += 1
        lines = [norm(ln) for sec in parse_document(d["path"], d["title"]).sections for ln in sec.lines]
        gold = {sc._gold_triple(sc.ix.edges[tuple(k)]): sc.ix.edges[tuple(k)] for k in d["facts"]}
        ext: dict[tuple, list[dict]] = defaultdict(list)
        for r in by_doc[did]:
            ext[sc.ext_triple(r)].append(r)
        tps, fps, fns = set(gold) & set(ext), set(ext) - set(gold), set(gold) - set(ext)
        for bucket in (tot, by_type[d["type"]], by_fmt[d["format"]]):
            bucket["tp"] += len(tps); bucket["fp"] += len(fps); bucket["fn"] += len(fns)
        for t in tps: by_rel[t[1]]["tp"] += 1
        for t in fps: by_rel[t[1]]["fp"] += 1
        for t in fns: by_rel[t[1]]["fn"] += 1
        for t in fps:
            fp_kind["true in gold graph but not stated by this document" if t in sc.all_gold else "not in gold graph (hallucinated/mislinked)"] += 1
            if len(examples["false_positive"]) < max_examples:
                examples["false_positive"].append({"doc": did, "triple": [list(map(str, t[0])), t[1], list(map(str, t[2]))]})
        for t in fns:
            if len(examples["false_negative"]) < max_examples:
                examples["false_negative"].append({"doc": did, "triple": [list(map(str, t[0])), t[1], list(map(str, t[2]))]})
        g_ents = {x for t in gold for x in (t[0], t[2])}
        e_ents = {x for t in ext for x in (t[0], t[2])}
        ent["tp"] += len(g_ents & e_ents); ent["fp"] += len(e_ents - g_ents); ent["fn"] += len(g_ents - e_ents)
        for t in tps:  # temporal accuracy on correctly extracted relations
            g = gold[t]
            ends = [[norm(x) for x in surfaces(sc.ix.nodes[g["src"]])], [norm(x) for x in surfaces(sc.ix.nodes[g["dst"]])]]

            def stated(date):  # the date shares a line with both endpoints of this relationship
                return any(date in ln and all(any(x in ln for x in e) for e in ends) for ln in lines)
            if g.get("valid_from") and stated(g["valid_from"]):
                temporal["vf_stated"] += 1
                temporal["vf_correct"] += any(r["valid_from"] == g["valid_from"] for r in ext[t])
            if g.get("valid_to") and stated(g["valid_to"]):
                temporal["vt_stated"] += 1
                temporal["vt_correct"] += any(r["valid_to"] == g["valid_to"] for r in ext[t])
            if not g.get("valid_to"):
                temporal["open_edges"] += 1
                temporal["open_edges_wrongly_closed"] += any(r["valid_to"] for r in ext[t])
    acc = lambda a, b: round(temporal[a] / temporal[b], 4) if temporal[b] else None
    return {
        "documents_scored": docs_scored,
        "relations": _prf(tot["tp"], tot["fp"], tot["fn"]),
        "entities": _prf(ent["tp"], ent["fp"], ent["fn"]),
        "by_relation": {k: _prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(by_rel.items())},
        "by_document_type": {k: _prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(by_type.items())},
        "by_format": {k: _prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(by_fmt.items())},
        "temporal": {"valid_from_accuracy_when_stated": acc("vf_correct", "vf_stated"), "valid_from_stated": temporal["vf_stated"],
                     "valid_to_accuracy_when_stated": acc("vt_correct", "vt_stated"), "valid_to_stated": temporal["vt_stated"],
                     "open_edges_wrongly_closed": temporal["open_edges_wrongly_closed"], "open_edges": temporal["open_edges"]},
        "false_positive_kinds": dict(fp_kind),
        "examples": examples,
    }
