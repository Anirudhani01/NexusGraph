"""Score entity resolution against the gold graph.

Gold identity of a mention comes from the gold fact its relation matches (so a decision or a
requirement is labelled with its exact gold node, not just its name). Pairwise metrics ask: of the
mention pairs we merged, how many are really the same gold entity (precision), and of the pairs
that should merge, how many did we merge (recall). Edge metrics compare the resolved graph
(canonical ids mapped to gold ids by majority) with the gold edges the corpus states.
"""
from collections import Counter, defaultdict
from itertools import combinations

from backend.evaluation.extraction_metrics import Scorer


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def _prf(tp, pred, gold):
    p = tp / pred if pred else 1.0
    r = tp / gold if gold else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "pred_pairs": pred, "gold_pairs": gold, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def label_mentions(world: dict, manifest: list[dict], relations: list[dict]) -> dict[int, str]:
    """mention id -> gold node id, for mentions whose relation matches a fact the document states."""
    sc = Scorer(world)
    facts = {}
    for d in manifest:
        facts[d["document_id"]] = {}
        for k in d["facts"]:
            e = sc.ix.edges[tuple(k)]
            facts[d["document_id"]].setdefault(sc._gold_triple(e), e)
    labels = {}
    for i, r in enumerate(relations):
        e = facts.get(r["source_document_id"], {}).get(sc.ext_triple(r))
        if e is not None:
            labels[2 * i], labels[2 * i + 1] = e["src"], e["dst"]
    return labels


def evaluate_resolution(world: dict, manifest: list[dict], relations: list[dict], res, max_examples: int = 8) -> dict:
    labels = label_mentions(world, manifest, relations)
    node_label = {n["id"]: n["label"] for n in world["nodes"]}
    cell = defaultdict(Counter)  # gold label -> (pred cluster, gold id) -> count
    pred_sz, gold_sz = defaultdict(Counter), defaultdict(Counter)
    for mid, gid in labels.items():
        cid = res.mention_cluster.get(mid)
        if cid is None:
            continue
        lab = node_label[gid]
        cell[lab][(cid, gid)] += 1
        pred_sz[lab][cid] += 1
        gold_sz[lab][gid] += 1
    by_type, tot = {}, Counter()
    for lab in cell:
        tp = sum(_pairs(n) for n in cell[lab].values())
        pr, go = sum(_pairs(n) for n in pred_sz[lab].values()), sum(_pairs(n) for n in gold_sz[lab].values())
        by_type[lab] = _prf(tp, pr, go)
        tot["tp"] += tp; tot["pr"] += pr; tot["go"] += go

    cluster_golds = defaultdict(Counter)
    gold_clusters = defaultdict(set)
    for (cid, gid), n in ((k, v) for lab in cell for k, v in cell[lab].items()):
        cluster_golds[cid][gid] += n
        gold_clusters[gid].add(cid)
    over = {cid: g for cid, g in cluster_golds.items() if len(g) > 1}
    split = {gid: c for gid, c in gold_clusters.items() if len(c) > 1}
    cname = {n["id"]: (n.get("name") or n.get("title") or n.get("description")) for n in world["nodes"]}

    # edge-level: map predicted canonical ids to gold ids by majority of their labelled mentions
    cid_gold = {cid: g.most_common(1)[0][0] for cid, g in cluster_golds.items()}
    gold_edges = set()
    for d in manifest:
        for k in d["facts"]:
            gold_edges.add((k[0], k[1], k[2]))
    pred_edges, unmapped = set(), 0
    for r in res.relations:
        s, t = cid_gold.get(r["src_cid"]), cid_gold.get(r["dst_cid"])
        if s is None or t is None:
            unmapped += 1
            continue
        pred_edges.add((r["relation"], s, t))
    tp = len(pred_edges & gold_edges)
    fp = len(pred_edges - gold_edges) + len({(r["relation"], r["src_cid"], r["dst_cid"]) for r in res.relations
                                              if r["src_cid"] not in cid_gold or r["dst_cid"] not in cid_gold})
    fn = len(gold_edges - pred_edges)
    p, rc = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    gold_nodes = {g for g in labels.values()}
    return {
        "labelled_mentions": len(labels),
        "pairwise_overall": _prf(tot["tp"], tot["pr"], tot["go"]),
        "pairwise_by_type": dict(sorted(by_type.items())),
        "entities": {"predicted_clusters_with_gold": len(cluster_golds), "predicted_total": len(res.clusters),
                     "gold_entities_mentioned": len(gold_nodes), "over_merged_clusters": len(over),
                     "split_gold_entities": len(split)},
        "graph_edges": {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(rc, 4),
                        "f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0},
        "examples": {
            "over_merged": [{"cluster": res.clusters[c].name, "gold": [cname[g] for g in gs][:4]}
                            for c, gs in list(over.items())[:max_examples]],
            "split": [{"gold": cname[g], "clusters": [res.clusters[c].name for c in cs][:4]}
                      for g, cs in list(split.items())[:max_examples]],
        },
    }
