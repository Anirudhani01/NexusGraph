"""Render enterprise documents from the gold graph (template-based, deterministic).

Every document is dated and states only facts that are valid on its own date, so
stale documents legitimately conflict with newer ones (the newer effective date wins).
Each document records the exact gold edges it states; `verify_documents` checks
that both endpoints of every stated edge actually appear in the text.
"""
import csv
import io
import json
import random
import re
from pathlib import Path

from data_generation.file_writers import read_text, write_document
from data_generation.world_index import WorldIndex, edge_key, surfaces, valid_at, display, ACCESS_RANK

# file formats cycled per document type so the corpus mixes md/docx/pdf/html
FORMATS = {"project_report": ["md", "docx", "pdf", "html"], "policy": ["pdf", "docx", "md"],
           "team_overview": ["docx", "md"]}

DOC_DIR = Path("datasets/raw/docs")
MANIFEST = Path("datasets/raw/manifest.json")


def _ref(rng, p: dict) -> str:
    """How a document refers to a project: full name, alias only, or both."""
    r = rng.random()
    alias = p["aliases"][rng.randrange(len(p["aliases"]))]
    if r < 0.5:
        return p["name"]
    if r < 0.8:
        return alias
    return f"{p['name']} ({alias})"


def _doc_access(ix: WorldIndex, facts: list[dict]) -> str:
    level = "public"
    for e in facts:
        if ACCESS_RANK[e["access_level"]] > ACCESS_RANK[level]:
            level = e["access_level"]
    return level


class Builder:
    def __init__(self, ix: WorldIndex, seed: int):
        self.ix = ix
        self.rng = random.Random(seed)
        self.docs: list[dict] = []
        self._type_count: dict[str, int] = {}

    def add(self, dtype: str, fmt: str, title: str, date: str, text: str, facts: list[dict]):
        # de-duplicate facts, keep order
        seen, uniq = set(), []
        for e in facts:
            if edge_key(e) not in seen:
                seen.add(edge_key(e))
                uniq.append(e)
        if dtype in FORMATS:
            n = self._type_count.get(dtype, 0)
            fmt = FORMATS[dtype][n % len(FORMATS[dtype])]
            self._type_count[dtype] = n + 1
        self.docs.append({
            "generation": "template",
            "document_id": f"DOC{len(self.docs) + 1:03d}", "title": title, "type": dtype, "format": fmt,
            "date": date, "as_of": date, "tenant_id": "acme", "access_level": _doc_access(self.ix, uniq),
            "facts": [list(edge_key(e)) for e in uniq], "text": text,
        })

    # ---- project report (as of a date; stale ones conflict with current ones)
    def project_report(self, p: dict, d: str):
        ix, rng = self.ix, self.rng
        pn = lambda: _ref(rng, p)
        facts: list[dict] = []
        L = [f"# Project Report: {pn()}", f"Report date: {d}", f"Status: {p['status']}", ""]
        for e in ix.in_at("OWNS", p["id"], d):
            L.append(f"The {ix.nodes[e['src']]['name']} team owns {pn()} (since {e['valid_from']}).")
            facts.append(e)
        for e in ix.in_at("MANAGES", p["id"], d):
            L.append(f"{ix.nodes[e['src']]['name']} is the project manager of {pn()}.")
            facts.append(e)
        ws = ix.in_at("WORKS_ON", p["id"], d)
        if ws:
            L.append("\n## Team members")
            for e in ws:
                L.append(f"- {ix.nodes[e['src']]['name']} works on {pn()} (since {e['valid_from']}).")
                facts.append(e)
        for etype, head, fmt in [("USES", "Technologies", "{p} uses {x}."),
                                 ("DEPENDS_ON", "System dependencies", "{p} depends on {x}."),
                                 ("GOVERNED_BY", "Governing policies", "{p} is governed by the {x}."),
                                 ("HAS_REQUIREMENT", "Requirements", "{p} has the requirement: {x}."),
                                 ("HAS_RISK", "Risks", "{p} has the risk: {x}.")]:
            es = ix.out_at(etype, p["id"], d)
            if es:
                L.append(f"\n## {head}")
                for e in es:
                    L.append("- " + fmt.format(p=pn(), x=display(ix.nodes[e["dst"]])))
                    facts.append(e)
        self.add("project_report", "md", f"Project Report - {p['name']} ({d})", d, "\n".join(L) + "\n", facts)

    # ---- meeting transcript
    def meeting(self, m: dict):
        ix, rng = self.ix, self.rng
        d = m["date"]
        pe = ix.inn[("DISCUSSED_IN", m["id"])][0]
        p = ix.nodes[pe["src"]]
        facts = [pe]
        L = [f"Meeting: {m['title']}", f"Date: {d}", ""]
        L.append(f"Agenda: status review of {_ref(rng, p)}.")
        for e in ix.in_at("MANAGES", p["id"], d):
            L.append(f"{ix.nodes[e['src']]['name']}, the project manager, opened the discussion on {_ref(rng, p)}.")
            facts.append(e)
        for pe2 in ix.out[("PRODUCED", m["id"])]:
            dec = ix.nodes[pe2["dst"]]
            L.append(f"Decision: {dec['description']}.")
            facts.append(pe2)
            for ae in ix.out[("AFFECTS", dec["id"])]:
                L.append(f"This decision affects {_ref(rng, ix.nodes[ae['dst']])}.")
                facts.append(ae)
            for ie in ix.out[("INFLUENCED_BY", dec["id"])]:
                L.append(f"The decision was influenced by the {ix.nodes[ie['dst']]['title']}.")
                facts.append(ie)
        self.add("meeting_transcript", "txt", m["title"], d, "\n".join(L) + "\n", facts)

    # ---- policy document
    def policy(self, pol: dict):
        ix, rng = self.ix, self.rng
        d = ix.as_of
        facts = []
        L = [f"# {pol['title']}", f"Updated: {d}", f"Version: {pol['version']}", "", "## Scope"]
        for e in ix.inn[("GOVERNED_BY", pol["id"])]:
            if valid_at(e, ix.as_of):
                L.append(f"- This policy governs {_ref(rng, ix.nodes[e['src']])}.")
                facts.append(e)
        for e in ix.out[("SUPERSEDES", pol["id"])]:
            L.append(f"\nThis version supersedes version {ix.nodes[e['dst']]['version']} of the {pol['title']} (effective {e['valid_from']}).")
            facts.append(e)
        self.add("policy", "md", f"{pol['title']} v{pol['version']}", d, "\n".join(L) + "\n", facts)

    # ---- team overview
    def team_overview(self, t: dict):
        ix = self.ix
        facts, d = [], ix.as_of
        L = [f"# Team Overview: {t['name']}", f"Updated: {d}", ""]
        for e in ix.out_at("PART_OF", t["id"], d):
            L.append(f"The {t['name']} team is part of the {ix.nodes[e['dst']]['name']} department.")
            facts.append(e)
        mem = ix.in_at("MEMBER_OF", t["id"], d)
        if mem:
            L.append("\n## Members")
            for e in mem:
                L.append(f"- {ix.nodes[e['src']]['name']} is a member of the {t['name']} team.")
                facts.append(e)
        for etype, head, fmt in [("OWNS", "Owned projects", "The {t} team owns {x}.")]:
            es = ix.out_at(etype, t["id"], d)
            if es:
                L.append(f"\n## {head}")
                for e in es:
                    L.append("- " + fmt.format(t=t["name"], x=_ref(self.rng, ix.nodes[e["dst"]])))
                    facts.append(e)
        dev = [e for e in ix.inn[("DEVELOPED_BY", t["id"])]]
        if dev:
            L.append("\n## Developed assets")
            for e in dev:
                L.append(f"- The {t['name']} team developed {ix.nodes[e['src']]['name']}.")
                facts.append(e)
        self.add("team_overview", "md", f"Team Overview - {t['name']}", d, "\n".join(L) + "\n", facts)

    # ---- announcement emails for each ownership / manager / team change
    def change_emails(self):
        ix = self.ix
        for et, verb in [("OWNS", "ownership"), ("MANAGES", "management"), ("MEMBER_OF", "team membership")]:
            ended = [e for e in ix.world["edges"] if e["type"] == et and e.get("valid_to")]
            for old in ended:
                nxt = [e for e in ix.world["edges"] if e["type"] == et and e["valid_from"] == old["valid_to"]
                       and (e["dst"] == old["dst"] if et != "MEMBER_OF" else e["src"] == old["src"])
                       and e is not old]
                if et == "MEMBER_OF":
                    nxt = [e for e in nxt if e["valid_to"] is None or e["valid_to"] > old["valid_to"]]
                if not nxt:
                    continue
                new = nxt[0]
                d = old["valid_to"]
                s_old, s_new = ix.nodes[old["src"]], ix.nodes[new["src"]]
                dst = ix.nodes[old["dst"]] if et != "MEMBER_OF" else None
                if et == "OWNS":
                    body = (f"Effective {d}, ownership of {_ref(self.rng, dst)} moves from the {s_old['name']} team "
                            f"to the {s_new['name']} team.")
                elif et == "MANAGES":
                    body = (f"Effective {d}, {s_new['name']} takes over as project manager of {_ref(self.rng, dst)} "
                            f"from {s_old['name']}.")
                else:
                    t_old, t_new = ix.nodes[old["dst"]], ix.nodes[new["dst"]]
                    body = f"Effective {d}, {s_old['name']} moves from the {t_old['name']} team to the {t_new['name']} team."
                text = f"Subject: Change in {verb}\nDate: {d}\n\n{body}\n"
                self.add("email", "txt", f"Change in {verb} ({d})", d, text, [old, new])

    # ---- department roster (csv)
    def roster(self, dep: dict):
        ix = self.ix
        d = ix.as_of
        facts, rows = [], []
        for we in ix.in_at("WORKS_IN", dep["id"], d):
            emp = ix.nodes[we["src"]]
            facts.append(we)
            me = ix.out_at("MEMBER_OF", emp["id"], d)
            team = ix.nodes[me[0]["dst"]]["name"] if me else ""
            if me:
                facts.append(me[0])
            rows.append([emp["name"], emp["designation"], dep["name"], team, we["valid_from"]])
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["employee", "designation", "department", "team", "since"])
        w.writerows(rows)
        self.add("roster", "csv", f"Roster - {dep['name']}", d, buf.getvalue(), facts)


def build_documents(world: dict, seed: int = 7) -> list[dict]:
    ix = WorldIndex(world)
    b = Builder(ix, seed)
    projects = ix.by_label("Project")
    for p in projects:
        b.project_report(p, ix.as_of)
    # historical reports: one snapshot the day before every ownership/manager/assignment/technology
    # change, so older documents legitimately conflict with the current one
    for p in projects:
        ends = {e["valid_to"] for e in world["edges"]
                if e.get("valid_to") and e["type"] in ("OWNS", "MANAGES", "WORKS_ON", "USES")
                and p["id"] in (e["src"], e["dst"])}
        for day in sorted(ends):
            d = _prev_day(day)
            if d < ix.as_of and ix.in_at("OWNS", p["id"], d):
                b.project_report(p, d)
    for m in ix.by_label("Meeting"):
        b.meeting(m)
    for pol in [n for n in ix.by_label("Policy") if int(n["id"][3:]) <= 30]:
        b.policy(pol)
    for t in ix.by_label("Team"):
        b.team_overview(t)
    b.change_emails()
    for dep in ix.by_label("Department"):
        b.roster(dep)
    return b.docs


def _prev_day(iso: str) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(iso) - timedelta(days=1)).isoformat()


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).lower()


def verify_documents(world: dict, docs: list[dict]) -> list[str]:
    """Return a list of problems; empty means every stated fact is present in its document."""
    ix = WorldIndex(world)
    problems = []
    for d in docs:
        low = _norm(d["text"])
        for key in d["facts"]:
            k = tuple(key)
            e = ix.edges.get(k)
            if e is None:
                problems.append(f"{d['document_id']}: fact {k} not in gold graph")
                continue
            # a transition notice may state the assignment that ended exactly on its date
            if not (valid_at(e, d["as_of"]) or e.get("valid_to") == d["as_of"]):
                problems.append(f"{d['document_id']}: fact {k} not valid on {d['as_of']}")
            for end in (e["src"], e["dst"]):
                if not any(_norm(s) in low for s in surfaces(ix.nodes[end])):
                    problems.append(f"{d['document_id']}: '{display(ix.nodes[end])}' missing for fact {k}")
    return problems


def save_documents(docs: list[dict]) -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    for f in DOC_DIR.glob("*"):
        f.unlink()
    manifest = []
    for d in docs:
        slug = re.sub(r"[^a-z0-9]+", "-", d["title"].lower()).strip("-")[:50]
        path = DOC_DIR / f"{d['document_id']}_{slug}.{d['format']}"
        write_document(d, path)
        manifest.append({k: v for k, v in d.items() if k != "text"} | {"path": str(path)})
    MANIFEST.write_text(json.dumps(manifest, indent=1))


def verify_saved_files(world: dict, docs: list[dict]) -> list[str]:
    """Re-read every written file (docx/pdf/html included) and re-verify its facts survive the format."""
    reread = []
    for d in docs:
        slug = re.sub(r"[^a-z0-9]+", "-", d["title"].lower()).strip("-")[:50]
        path = DOC_DIR / f"{d['document_id']}_{slug}.{d['format']}"
        reread.append(d | {"text": read_text(path)})
    return verify_documents(world, reread)


if __name__ == "__main__":
    from collections import Counter
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    docs = build_documents(world)
    problems = verify_documents(world, docs)
    assert not problems, "\n".join(problems[:20])
    save_documents(docs)
    file_problems = verify_saved_files(world, docs)
    assert not file_problems, "\n".join(file_problems[:20])
    print(f"{len(docs)} documents -> {DOC_DIR}; types: {dict(Counter(d['type'] for d in docs))}")
    print(f"formats: {dict(Counter(d['format'] for d in docs))}")
    print(f"total facts stated: {sum(len(d['facts']) for d in docs)}; all verified (text and re-read files)")
