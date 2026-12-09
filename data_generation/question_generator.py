"""Benchmark questions computed from gold-graph paths (exact answers, no LLM).

Categories: single_hop, multi_hop, cross_document, temporal, aggregation.
A question is kept only if every edge it needs is stated by at least one document,
so each question is answerable from the corpus. Each question is generated for the
"confidential" user and, where access filtering changes the answer, also for an
"internal" user (expected answer then excludes restricted evidence).
"""
import json
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from data_generation.world_index import WorldIndex, edge_key, display

OUT_DIR = Path("datasets/benchmark")
DEV_FRACTION = 0.4


def _shift(iso: str, days: int) -> str:
    return (date.fromisoformat(iso) + timedelta(days=days)).isoformat()


class Gen:
    def __init__(self, world: dict, docs: list[dict], seed: int):
        self.ix = WorldIndex(world)
        self.rng = random.Random(seed)
        self.facts_to_docs = defaultdict(list)
        for d in docs:
            for k in d["facts"]:
                self.facts_to_docs[tuple(k)].append(d["document_id"])
        self.specs = []  # (category, subtype, builder(level) -> dict | None)

    # ---------- helpers
    def ref(self, p: dict) -> str:
        return self.rng.choice([p["name"]] * 3 + p["aliases"][:1])

    def make(self, category, subtype, level, question, answer, edges, entities, as_of=None, groups=None):
        ix = self.ix
        edges = [e for e in edges if ix.visible(e, level)]
        if not edges or (not isinstance(answer, int) and not list(answer)):
            return None  # nothing to answer from (e.g. no visible project uses this technology)
        evidence = []
        for e in edges:
            docs = self.facts_to_docs.get(edge_key(e))
            if not docs:
                return None  # not answerable from the corpus
            evidence.append({"edge": list(edge_key(e)), "docs": docs})
        q = {
            "category": category, "subtype": subtype, "question": question, "user_access": level,
            "answer_type": "count" if isinstance(answer, int) else "set",
            "answer": answer if isinstance(answer, int) else sorted(set(answer)),
            "expected_entities": sorted(set(entities)),
            "expected_edges": [list(edge_key(e)) for e in edges],
            "evidence": evidence, "as_of": as_of or ix.as_of, "time_constrained": category == "temporal",
        }
        if groups:
            q["answer_groups"] = {k: sorted(set(v)) for k, v in groups.items()}
        return q

    def spec(self, category, subtype, fn):
        self.specs.append((category, subtype, fn))

    def users(self, tech: dict, level: str) -> list[dict]:
        """Current USES edges into a technology (a method, not a loop-local closure, to avoid late binding)."""
        return self.vis(self.ix.in_at("USES", tech["id"]), level)

    def vis(self, items, level):
        return [e for e in items if self.ix.visible(e, level)]

    # ---------- templates
    def build_specs(self):
        ix = self.ix
        N = ix.nodes
        projects, techs = ix.by_label("Project"), ix.by_label("Technology")
        teams, systems = ix.by_label("Team"), ix.by_label("System")
        policies = [p for p in ix.by_label("Policy") if int(p["id"][3:]) <= 30]

        for p in projects:
            def s1(level, p=p):
                es = self.vis(ix.in_at("OWNS", p["id"]), level)
                return self.make("single_hop", "owner", level, f"Which team currently owns {self.ref(p)}?",
                                 [N[e["src"]]["name"] for e in es], es, [p["id"]] + [e["src"] for e in es])
            def s2(level, p=p):
                es = self.vis(ix.in_at("MANAGES", p["id"]), level)
                return self.make("single_hop", "manager", level, f"Who currently manages {self.ref(p)}?",
                                 [N[e["src"]]["name"] for e in es], es, [p["id"]] + [e["src"] for e in es])
            def s3(level, p=p):
                es = self.vis(ix.out_at("GOVERNED_BY", p["id"]), level)
                return self.make("single_hop", "policies", level, f"Which policies govern {self.ref(p)}?",
                                 [N[e["dst"]]["title"] for e in es], es, [p["id"]] + [e["dst"] for e in es])
            def s5(level, p=p):
                es = self.vis(ix.out_at("USES", p["id"]), level)
                return self.make("single_hop", "technologies", level, f"Which technologies does {self.ref(p)} use?",
                                 [N[e["dst"]]["name"] for e in es], es, [p["id"]] + [e["dst"] for e in es])
            def a2(level, p=p):
                es = self.vis(ix.in_at("WORKS_ON", p["id"]), level)
                return self.make("aggregation", "team_size", level, f"How many employees currently work on {self.ref(p)}?",
                                 len(es), es, [p["id"]])
            for f in (s1, s2, s3, s5):
                self.spec("single_hop", f.__name__, f)
            self.spec("aggregation", "a2", a2)

        for t in teams:
            def s4(level, t=t):
                es = self.vis(ix.out_at("PART_OF", t["id"]), level)
                return self.make("single_hop", "department", level, f"Which department does the {t['name']} team belong to?",
                                 [N[e["dst"]]["name"] for e in es], es, [t["id"]] + [e["dst"] for e in es])
            def a3(level, t=t):
                es = self.vis(ix.out_at("OWNS", t["id"]), level)
                return self.make("aggregation", "owned_projects", level, f"How many projects does the {t['name']} team currently own?",
                                 len(es), es, [t["id"]])
            self.spec("single_hop", "s4", s4)
            self.spec("aggregation", "a3", a3)

        for t in techs:
            def m1(level, t=t):
                u = self.users(t, level)
                own = [o for e in u for o in self.vis(ix.in_at("OWNS", e["src"]), level)]
                return self.make("multi_hop", "teams_using_tech", level, f"Which teams own projects that use {t['name']}?",
                                 [N[o["src"]]["name"] for o in own], u + own, [t["id"]] + [e["src"] for e in u] + [o["src"] for o in own])
            def m2(level, t=t):
                u = self.users(t, level)
                ws = [w for e in u for w in self.vis(ix.in_at("WORKS_ON", e["src"]), level)]
                if len({w["src"] for w in ws}) > 15:
                    return None
                return self.make("multi_hop", "employees_using_tech", level,
                                 f"Which employees currently work on projects that use {t['name']}?",
                                 [N[w["src"]]["name"] for w in ws], u + ws, [t["id"]] + [e["src"] for e in u] + [w["src"] for w in ws])
            def m3(level, t=t):
                u = self.users(t, level)
                gp = [g for e in u for g in self.vis(ix.out_at("GOVERNED_BY", e["src"]), level)]
                if len({g["dst"] for g in gp}) > 15:
                    return None
                return self.make("multi_hop", "policies_for_tech", level,
                                 f"Which policies govern the projects that use {t['name']}?",
                                 [N[g["dst"]]["title"] for g in gp], u + gp, [t["id"]] + [e["src"] for e in u] + [g["dst"] for g in gp])
            def m5(level, t=t):
                u = self.users(t, level)
                mg = [m for e in u for m in self.vis(ix.in_at("MANAGES", e["src"]), level)]
                return self.make("multi_hop", "managers_using_tech", level, f"Who manages the projects that use {t['name']}?",
                                 [N[m["src"]]["name"] for m in mg], u + mg, [t["id"]] + [e["src"] for e in u] + [m["src"] for m in mg])
            def a4(level, t=t):
                u = self.users(t, level)
                return self.make("aggregation", "tech_usage", level, f"How many projects currently use {t['name']}?", len(u), u, [t["id"]])
            for f in (m1, m2, m3, m5):
                self.spec("multi_hop", f.__name__, f)
            self.spec("aggregation", "a4", a4)
            if t.get("internal"):
                dev = ix.out["DEVELOPED_BY", t["id"]] if ("DEVELOPED_BY", t["id"]) in ix.out else []
                for de in dev:
                    def m4(level, t=t, de=de):
                        if not ix.visible(de, level):
                            return None
                        u = self.users(t, level)
                        ws = [w for e in u for w in self.vis(ix.in_at("WORKS_ON", e["src"]), level)]
                        gp = [g for e in u for g in self.vis(ix.out_at("GOVERNED_BY", e["src"]), level)]
                        emp = [N[w["src"]]["name"] for w in ws]
                        pol = [N[g["dst"]]["title"] for g in gp]
                        if len(set(emp)) + len(set(pol)) > 30:
                            return None
                        team = N[de["dst"]]
                        return self.make("multi_hop", "motivating_example", level,
                                         f"Which employees currently work on projects that use the {t['name']} developed by "
                                         f"the {team['name']} team, and which policies govern those projects?",
                                         emp + pol, [de] + u + ws + gp,
                                         [t["id"], team["id"]] + [e["src"] for e in u],
                                         groups={"employees": emp, "policies": pol})
                    self.spec("multi_hop", "m4", m4)

        for pol in policies:
            def c1(level, pol=pol):
                inf = self.vis(ix.inn[("INFLUENCED_BY", pol["id"])], level)
                aff = [a for e in inf for a in self.vis(ix.out[("AFFECTS", e["src"])], level)]
                return self.make("cross_document", "projects_via_decisions", level,
                                 f"Which projects were affected by decisions influenced by the {pol['title']}?",
                                 [N[a["dst"]]["name"] for a in aff], inf + aff,
                                 [pol["id"]] + [e["src"] for e in inf] + [a["dst"] for a in aff])
            def c2(level, pol=pol):
                gv = self.vis(ix.in_at("GOVERNED_BY", pol["id"]), level)
                mt = [m for e in gv for m in self.vis(ix.out[("DISCUSSED_IN", e["src"])], level)]
                if len(mt) > 15:
                    return None
                return self.make("cross_document", "meetings_for_policy", level,
                                 f"Which meetings discussed projects governed by the {pol['title']}?",
                                 [f"{N[m['dst']]['title']} ({N[m['dst']]['date']})" for m in mt], gv + mt,
                                 [pol["id"]] + [e["src"] for e in gv] + [m["dst"] for m in mt])
            def c4(level, pol=pol):
                inf = self.vis(ix.inn[("INFLUENCED_BY", pol["id"])], level)
                aff = [a for e in inf for a in self.vis(ix.out[("AFFECTS", e["src"])], level)]
                own = [o for a in aff for o in self.vis(ix.in_at("OWNS", a["dst"]), level)]
                return self.make("cross_document", "teams_via_decisions", level,
                                 f"Which teams own projects affected by decisions influenced by the {pol['title']}?",
                                 [N[o["src"]]["name"] for o in own], inf + aff + own,
                                 [pol["id"]] + [e["src"] for e in inf] + [o["src"] for o in own])
            for f in (c1, c2, c4):
                self.spec("cross_document", f.__name__, f)
        for p in projects:
            def c3(level, p=p):
                mt = self.vis(ix.out[("DISCUSSED_IN", p["id"])], level)
                dec = [d for m in mt for d in self.vis(ix.out[("PRODUCED", m["dst"])], level)]
                return self.make("cross_document", "decisions_for_project", level,
                                 f"What decisions were produced by meetings about {self.ref(p)}?",
                                 [N[d["dst"]]["description"] for d in dec], mt + dec,
                                 [p["id"]] + [m["dst"] for m in mt] + [d["dst"] for d in dec])
            self.spec("cross_document", "c3", c3)

        for sy in systems:
            def a1(level, sy=sy):
                es = [e for e in self.vis(ix.in_at("DEPENDS_ON", sy["id"]), level) if N[e["src"]]["status"] == "active"]
                return self.make("aggregation", "active_dependents", level,
                                 f"How many active projects depend on the {sy['name']}?", len(es), es, [sy["id"]] + [e["src"] for e in es])
            self.spec("aggregation", "a1", a1)

        # temporal: before/after each ended ownership / management / team-membership edge
        for et, qfmt, who in [("MANAGES", "Who managed {p} on {d}?", "src"), ("OWNS", "Which team owned {p} on {d}?", "src")]:
            for old in [e for e in ix.world["edges"] if e["type"] == et and e.get("valid_to")]:
                p = N[old["dst"]]
                for shift, tag in [(-10, "before"), (10, "after")]:
                    d = _shift(old["valid_to"], shift)
                    if d < old["valid_from"]:
                        continue
                    def t12(level, p=p, d=d, et=et, qfmt=qfmt, tag=tag):
                        es = self.vis(ix.in_at(et, p["id"], d), level)
                        return self.make("temporal", f"{et.lower()}_{tag}", level, qfmt.format(p=self.ref(p), d=d),
                                         [N[e["src"]]["name"] for e in es], es, [p["id"]] + [e["src"] for e in es], as_of=d)
                    self.spec("temporal", f"{et}_{tag}", t12)
        for et, qfmt, who, end in [("WORKS_ON", "Which employees worked on {p} on {d}?", "src", "dst"),
                                   ("USES", "Which technologies did {p} use on {d}?", "dst", "src")]:
            for old in [e for e in ix.world["edges"] if e["type"] == et and e.get("valid_to")]:
                p = N[old[end]]
                span = (date.fromisoformat(old["valid_to"]) - date.fromisoformat(old["valid_from"])).days
                for d, tag in [(_shift(old["valid_from"], span // 2), "during"), (_shift(old["valid_to"], 10), "after")]:
                    if d >= ix.as_of or d < old["valid_from"]:
                        continue
                    def t45(level, p=p, d=d, et=et, qfmt=qfmt, who=who):
                        es = self.vis(ix.in_at(et, p["id"], d) if et == "WORKS_ON" else ix.out_at(et, p["id"], d), level)
                        key = "name"
                        return self.make("temporal", f"{et.lower()}_at_date", level, qfmt.format(p=self.ref(p), d=d),
                                         [N[e[who]][key] for e in es], es, [p["id"]] + [e[who] for e in es], as_of=d)
                    self.spec("temporal", f"{et}_{tag}", t45)
        for old in [e for e in ix.world["edges"] if e["type"] == "MEMBER_OF" and e.get("valid_to")]:
            emp = N[old["src"]]
            for shift, tag in [(-10, "before"), (10, "after")]:
                d = _shift(old["valid_to"], shift)
                if d < old["valid_from"]:
                    continue
                def t3(level, emp=emp, d=d):
                    es = self.vis(ix.out_at("MEMBER_OF", emp["id"], d), level)
                    return self.make("temporal", "team_membership", level, f"Which team was {emp['name']} a member of on {d}?",
                                     [N[e["dst"]]["name"] for e in es], es, [emp["id"]] + [e["dst"] for e in es], as_of=d)
                self.spec("temporal", f"MEMBER_OF_{tag}", t3)

    # ---------- assemble
    def generate(self) -> list[dict]:
        self.build_specs()
        out, seen = [], set()
        for category, subtype, fn in self.specs:
            full = fn("confidential")
            if full is None:
                continue
            for q in [full] + ([r] if (r := fn("internal")) and (r["answer"], r["expected_edges"]) != (full["answer"], full["expected_edges"]) else []):
                key = (q["question"], q["user_access"])
                if key not in seen:
                    seen.add(key)
                    out.append(q)
        return out


def build_benchmark(world: dict, docs: list[dict], seed: int = 11, max_questions: int = 500) -> list[dict]:
    qs = Gen(world, docs, seed).generate()
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for q in qs:
        by_cat[q["category"]].append(q)
    # keep every temporal question (hypothesis H4); sample other categories proportionally to fit the cap
    if len(qs) > max_questions:
        temporal = by_cat.pop("temporal", [])
        others = sum(len(v) for v in by_cat.values())
        budget = max_questions - len(temporal)
        for cat, items in sorted(by_cat.items()):
            rng.shuffle(items)
            by_cat[cat] = items[: max(1, int(len(items) * budget / others))]
        by_cat["temporal"] = temporal
    final = []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        rng.shuffle(items)
        cut = round(len(items) * DEV_FRACTION)
        for i, q in enumerate(items):
            q["split"] = "dev" if i < cut else "test"
            final.append(q)
    final.sort(key=lambda q: (q["category"], q["subtype"], q["question"], q["user_access"]))
    for i, q in enumerate(final):
        q["question_id"] = f"Q{i + 1:04d}"
    return final


def save_benchmark(qs: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        (OUT_DIR / f"{split}.json").write_text(json.dumps([q for q in qs if q["split"] == split], indent=1))
    (OUT_DIR / "all.json").write_text(json.dumps(qs, indent=1))


if __name__ == "__main__":
    from collections import Counter
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    manifest = json.loads(Path("datasets/raw/manifest.json").read_text())
    qs = build_benchmark(world, manifest)
    save_benchmark(qs)
    print(f"{len(qs)} questions -> {OUT_DIR}")
    print("by category:", dict(Counter(q["category"] for q in qs)))
    print("by split:", dict(Counter(q["split"] for q in qs)), "| by access:", dict(Counter(q["user_access"] for q in qs)))
