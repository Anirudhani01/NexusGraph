"""Reword a stratified sample of dev questions so the classifiers can be tested on wording they were not built on.

usage: python -m data_generation.paraphrase_questions [--per-category 8]
Gemini rewrites each question; a rewrite is kept only if every entity name and date from the original is still present
verbatim. The gold category and answer are unchanged (same question, different words). Dev split only.
"""
import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from backend.evaluation.benchmark import load_questions
from backend.knowledge_graph.graph_builder import get_driver
from backend.llm.gemini_client import GeminiClient
from backend.config import settings
from backend.retrieval.graph_retriever import ISO_DATE, EntityLinker, norm_q

PROMPT = """Rewrite this question about a company so it sounds like a different person asked it, using different
sentence structure and wording (for example informal, indirect or longer phrasing). Keep EXACTLY the same meaning.
Keep these names and dates verbatim, character for character: {keep}

Question: {question}"""


class Out(BaseModel):
    question: str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=8)
    a = ap.parse_args()
    qs = load_questions("dev", a.per_category, None)
    linker, client = EntityLinker(get_driver()), GeminiClient()
    kept, rejected = [], 0
    for q in qs:
        must = [e.name for e in linker.link(q["question"], access_level="confidential")] + ISO_DATE.findall(q["question"])
        out = client.structured(PROMPT.format(keep="; ".join(must) or "(none)", question=q["question"]), Out, model=settings.llm_fast_model)
        if all(m.lower() in out.question.lower() for m in must) and norm_q(out.question) != norm_q(q["question"]):
            kept.append({**q, "original_question": q["question"], "question": out.question})
        else:
            rejected += 1
    Path("datasets/benchmark/dev_paraphrased.json").write_text(json.dumps(kept, indent=1))
    print(f"kept {len(kept)}, rejected {rejected}")
    for q in kept[:6]:
        print("-", q["original_question"], "\n  ->", q["question"])


if __name__ == "__main__":
    main()
