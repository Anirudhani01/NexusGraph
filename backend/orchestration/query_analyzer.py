"""Query analysis: decide what kind of question this is, then which retrieval strategy suits it.

Two classifiers share one interface (`classify(question) -> QueryAnalysis`):
  * RuleClassifier: keyword/regex rules, free and instant (also the ablation baseline).
  * LLMClassifier: one short structured call to the fast model, cached.
`route()` maps the query type to a strategy. The map is tuned on the dev split only (see PLAN.md 2.6).
"""
import re
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from backend.config import settings
from backend.retrieval.graph_retriever import ISO_DATE, norm_q, relation_hints

QUERY_TYPES = ("single_hop", "multi_hop", "cross_document", "temporal", "aggregation")
QueryType = Literal["single_hop", "multi_hop", "cross_document", "temporal", "aggregation"]

# Strategy per query type. Tuned on dev (week 8): graph retrieval is complete and cheap for questions about
# structure; documents add value when the answer lives in meetings/decisions or when text must be read.
ROUTES = {"single_hop": "graph", "multi_hop": "graph", "aggregation": "graph", "temporal": "graph",
          "cross_document": "hybrid"}


@dataclass
class QueryAnalysis:
    query_type: str
    as_of: str | None = None
    method: str = "rule"
    latency_s: float = 0.0


AGG = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal\b")
TEMPORAL = re.compile(r"\b(before|after|as of|used to|previously|formerly|until|since|at the time|back in|in 20\d\d|"
                      r"history|historical)\b")
CROSS_DOC = re.compile(r"\bdecision|\bmeeting|\bdiscuss|\binfluenc|\baffect|\brisk|\brequirement")


class RuleClassifier:
    name = "rule"

    def classify(self, question: str) -> QueryAnalysis:
        t0 = time.time()
        q = norm_q(question)
        date = ISO_DATE.search(question)
        if AGG.search(q):
            kind = "aggregation"
        elif date or TEMPORAL.search(q):
            kind = "temporal"
        elif CROSS_DOC.search(q):
            kind = "cross_document"
        elif relation_hints(question)[1] >= 2 or re.search(r"\b(projects?|teams?|employees?) (that|which|who)\b", q):
            kind = "multi_hop"
        else:
            kind = "single_hop"
        return QueryAnalysis(kind, date.group(1) if date else None, "rule", round(time.time() - t0, 5))


class _Out(BaseModel):
    query_type: QueryType
    as_of: str | None = None


LLM_PROMPT = """Classify an enterprise knowledge question (employees, teams, projects, technologies, policies,
vendors, meetings, decisions, requirements, risks). Pick exactly one type:

- single_hop: one relationship from one named entity. e.g. "Who manages the Atlas project?"
- multi_hop: follows a chain of 2+ relationships through intermediate entities. e.g. "Who manages the projects that use Redis?"
- cross_document: the answer needs facts stated in different documents such as meetings and decisions, usually
  through decisions, meetings, influences or effects. e.g. "Which projects were affected by decisions made in the Q3 review?"
- temporal: asks about a past date, a change over time, or what held before/after a date. e.g. "Who worked on Atlas on 2025-03-01?"
- aggregation: asks for a count or total. e.g. "How many projects does the Data team own?"

If the question contains an explicit date (YYYY-MM-DD) put it in as_of, otherwise null.

Question: {question}"""


class LLMClassifier:
    name = "llm"

    def __init__(self, client, model: str | None = None):
        self.client, self.model = client, model or settings.llm_fast_model

    def prompt(self, question: str) -> str:
        return LLM_PROMPT.format(question=question)

    def is_cached(self, question: str) -> bool:
        return self.client.is_cached_structured(self.prompt(question), _Out, self.model)

    def classify(self, question: str) -> QueryAnalysis:
        t0 = time.time()
        try:
            out = self.client.structured(self.prompt(question), _Out, model=self.model)
            return QueryAnalysis(out.query_type, out.as_of, "llm", round(time.time() - t0, 4))
        except Exception:  # quota or network: fall back to rules so a query is never blocked on the classifier
            a = RuleClassifier().classify(question)
            a.method = "rule-fallback"
            return a


def route(analysis: QueryAnalysis, n_linked: int | None = None) -> str:
    """Strategy for a classified question. If no entity in the question is known to the graph, graph retrieval cannot
    help, so fall back to vector search."""
    strategy = ROUTES[analysis.query_type]
    if n_linked == 0 and strategy in ("graph", "hybrid"):
        return "vector"
    return strategy
