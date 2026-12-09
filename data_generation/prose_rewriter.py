"""Rewrite template documents into natural enterprise prose with Gemini, safely.

A rewrite is accepted only if (1) every fact the document must state is still present,
(2) the set of ISO dates is unchanged, and (3) it mentions no gold-graph entity that the
original did not (no invented relationships). Otherwise we retry once with feedback and
finally fall back to the template text. Responses are cached, so reruns are free.
"""
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.config import settings
from backend.llm.gemini_client import GeminiClient
from data_generation.document_generator import (build_documents, save_documents, verify_documents,
                                                verify_saved_files)
from data_generation.world_index import WorldIndex, surfaces

REWRITE_TYPES = {"project_report", "meeting_transcript", "policy", "team_overview", "email"}
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

PROMPT = """You are rewriting an internal company document so it reads like natural enterprise writing.

Rules (strict):
- Keep EVERY proper noun exactly as written: people, teams, departments, projects (including codes such as BA-101), technologies, systems, policies (and their versions), meetings and decisions.
- Keep every date, version number and count exactly as written. Do not add, remove or change any of them.
- Do not add any new fact, person, team, project, technology, policy or claim. Every statement of who owns, manages, works on, uses, depends on or is governed by what must be preserved, and nothing else may be asserted.
- Do not imply causation, sequence or motive between statements (no 'resulting in', 'because', 'therefore', 'led to'); keep separate statements separate.
- Vary sentence structure and wording; you may merge or reorder sentences and add neutral connective phrasing.
- Keep the document's overall format: keep '#'/'##' headings and '- ' bullet lines if the original has them. Plain text only: no bold, no tables.

Document type: {dtype}

Original document:
---
{text}
---
{feedback}
Return only the rewritten document."""


def _clean(text: str) -> str:
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"(?m)^\s*[\*•]\s+", "- ", text)
    return text.strip() + "\n"


class Rewriter:
    def __init__(self, world: dict, client: GeminiClient):
        self.world = world
        self.client = client
        ix = WorldIndex(world)
        # every entity surface in the gold graph (3+ chars), matched case-sensitively on word boundaries
        pats = {s for n in world["nodes"] for s in surfaces(n) if len(s) >= 3}
        self.entity_re = re.compile(r"(?<!\w)(" + "|".join(re.escape(s) for s in sorted(pats, key=len, reverse=True)) + r")(?!\w)")

    def problems(self, doc: dict, new_text: str) -> list[str]:
        out = [p for p in verify_documents(self.world, [doc | {"text": new_text}])]
        if set(DATE_RE.findall(new_text)) != set(DATE_RE.findall(doc["text"])):
            out.append("the set of dates differs from the original")
        extra = set(self.entity_re.findall(new_text)) - set(self.entity_re.findall(doc["text"]))
        if extra:
            out.append(f"mentions entities not in the original: {sorted(extra)[:5]}")
        return out

    def rewrite(self, doc: dict) -> dict:
        if doc["type"] not in REWRITE_TYPES:
            return doc
        feedback = ""
        for _ in range(2):
            raw = self.client.generate(PROMPT.format(dtype=doc["type"].replace("_", " "), text=doc["text"], feedback=feedback),
                                       model=settings.llm_fast_model)
            new = _clean(raw)
            probs = self.problems(doc, new)
            if not probs:
                return doc | {"text": new, "generation": "gemini"}
            feedback = ("Your previous attempt was rejected because: " + "; ".join(probs[:4]) +
                        ". Fix this while keeping all original names and dates.\n")
        return doc | {"generation": "template (rewrite rejected)"}


def main():
    world = json.loads(Path("datasets/gold_graph/world.json").read_text())
    docs = build_documents(world)
    client = GeminiClient()
    rw = Rewriter(world, client)
    with ThreadPoolExecutor(max_workers=6) as ex:
        out = list(ex.map(rw.rewrite, docs))
    problems = verify_documents(world, out)
    assert not problems, "\n".join(problems[:20])
    save_documents(out)
    file_problems = verify_saved_files(world, out)
    assert not file_problems, "\n".join(file_problems[:20])
    print("generation:", dict(Counter(d["generation"] for d in out)))
    print(f"Gemini calls: {client.usage.calls}, cache hits: {client.usage.cache_hits}, "
          f"tokens in/out: {client.usage.input_tokens}/{client.usage.output_tokens}")


if __name__ == "__main__":
    sys.exit(main())
