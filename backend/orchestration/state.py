"""LangGraph state for the question-answering workflow."""
from typing import Any, TypedDict

from backend.retrieval.baselines import Evidence


class GraphRAGState(TypedDict, total=False):
    question: str
    user_id: str
    tenant_id: str
    user_access: str
    strategy: str              # vector | graph | hybrid (fixed for now; chosen adaptively from week 8)
    query_type: str
    entities: list[tuple[str, str]]
    retrieval_strategy: str
    attempt: int
    max_attempts: int
    vector_results: list[dict[str, Any]]
    graph_results: dict[str, Any]
    evidence: Evidence
    answer: dict[str, Any]
    citations: list[dict[str, Any]]
    confidence: float
    llm_calls: int
    trace: list[str]
