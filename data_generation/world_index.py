"""Lookup helpers over the gold world."""
from collections import defaultdict

ACCESS_RANK = {"public": 0, "internal": 1, "confidential": 2}


def edge_key(e: dict) -> tuple:
    return (e["type"], e["src"], e["dst"], e.get("valid_from"))


def valid_at(e: dict, d: str) -> bool:
    """Valid on ISO date d: valid_from <= d < valid_to (null valid_to = still current)."""
    vf, vt = e.get("valid_from"), e.get("valid_to")
    return (vf is None or vf <= d) and (vt is None or d < vt)


def display(n: dict) -> str:
    return n.get("name") or n.get("title") or n.get("description") or n["id"]


def surfaces(n: dict) -> list[str]:
    s = [display(n)] + list(n.get("aliases", []))
    return [x for x in s if x]


class WorldIndex:
    def __init__(self, world: dict):
        self.world = world
        self.as_of = world["as_of"]
        self.nodes = {n["id"]: n for n in world["nodes"]}
        assert len(self.nodes) == len(world["nodes"]), "node ids must be globally unique"
        self.edges = {edge_key(e): e for e in world["edges"]}
        self.out = defaultdict(list)  # (type, src) -> edges
        self.inn = defaultdict(list)  # (type, dst) -> edges
        for e in world["edges"]:
            self.out[(e["type"], e["src"])].append(e)
            self.inn[(e["type"], e["dst"])].append(e)

    def by_label(self, label: str) -> list[dict]:
        return [n for n in self.world["nodes"] if n["label"] == label]

    def out_at(self, etype: str, src: str, d: str | None = None) -> list[dict]:
        d = d or self.as_of
        return [e for e in self.out[(etype, src)] if valid_at(e, d)]

    def in_at(self, etype: str, dst: str, d: str | None = None) -> list[dict]:
        d = d or self.as_of
        return [e for e in self.inn[(etype, dst)] if valid_at(e, d)]

    def visible(self, x: dict, level: str) -> bool:
        return ACCESS_RANK[x["access_level"]] <= ACCESS_RANK[level]
