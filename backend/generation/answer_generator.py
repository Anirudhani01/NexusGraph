"""Answer generation shared by every system, so retrieval is the only thing that differs.

The LLM sees numbered evidence ([C1] chunks, [G1] graph facts) and returns structured JSON:
items (names) or a count, plus the ids it relied on. Citations are validated against the evidence.
"""
from pydantic import BaseModel, Field

from backend.config import settings
from backend.llm.gemini_client import GeminiClient
from backend.retrieval.baselines import Evidence
from backend.retrieval.graph_retriever import question_date


class AnswerOut(BaseModel):
    items: list[str] = Field(default_factory=list, description="Answer items (names) exactly as written in the evidence.")
    count: int | None = Field(default=None, description="Integer answer for 'how many' questions.")
    citations: list[str] = Field(default_factory=list, description="Evidence ids used, e.g. C3, G7.")
    insufficient_evidence: bool = False


PROMPT = """You answer questions about a company using ONLY the evidence below.

Rules:
- Put the answer in `items`: short names (people, teams, projects, technologies, policies, departments, decisions...) written exactly as in the evidence. For meetings write "title (date)".
- For "how many" questions set `count` to the integer and leave `items` empty.
- If the evidence does not contain the answer, set `insufficient_evidence` to true and leave items empty. Do not guess.
- Today is {today}. "Currently" means as of today. If the question names a date, answer as of that date: a relationship holds from its start date until its end date (if any).
- Documents are dated. If documents conflict, the newer document wins unless the question asks about an earlier date.
- In `citations` list the ids ([C1], [G3]...) of the evidence you used.

Question: {question}

Evidence:
{evidence}
"""


def format_evidence(ev: Evidence) -> str:
    parts = []
    for c in ev.chunks:
        parts.append(f"[{c['eid']}] (document {c['document_id']}, dated {c['date']})\n{c['text']}")
    for f in ev.facts:
        def e(x):
            extra = f", {x['date']}" if x.get("date") else ""
            extra += f" v{x['version']}" if x.get("version") else ""
            return f"{x['label']} \"{x['name']}\"{extra}"
        when = f"valid from {f['valid_from']}" if f["valid_from"] else "start date not stated"
        if f["valid_to"]:
            when += f" until {f['valid_to']}"
        parts.append(f"[{f['fact_id']}] {e(f['src'])} -{f['relation']}-> {e(f['dst'])} | {when} | "
                     f"sources: {', '.join(f['source_document_ids'][:4])}")
    if parts and ev.meta.get("aliases"):  # tell the model which canonical entity an alias or code in the question means
        note = "; ".join(f'"{a}" is {lab} "{name}"' for a, lab, name in ev.meta["aliases"])
        parts.insert(0, f"(Names in the question: {note}. Evidence uses the full names.)")
    return "\n".join(parts) if parts else "(no evidence was retrieved)"


def build_prompt(q: dict, ev: Evidence) -> str:
    today = question_date(q["question"])
    return PROMPT.format(today=settings.today if today == settings.today else today, question=q["question"],
                         evidence=format_evidence(ev))


def generate_answer(client: GeminiClient, q: dict, ev: Evidence, model: str | None = None) -> AnswerOut:
    return client.structured(build_prompt(q, ev), AnswerOut, model=model or settings.llm_generation_model)
