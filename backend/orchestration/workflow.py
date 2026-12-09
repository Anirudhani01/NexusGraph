"""LangGraph workflow:

  entity_extractor -> strategy_selector -> vector_retriever -> graph_retriever -> evidence_fusion
      -> answer_generator -> citation_validator --(weak answer and attempts left)--> evidence_expander -> vector_retriever ...
                                                 \\--(otherwise)--> END

The retry loop is bounded by `max_attempts` (default 2: one try plus one wider retry), so LLM calls per question
are capped. The retrieval nodes skip themselves when the strategy does not need them.
"""
from langgraph.graph import END, StateGraph

from backend.config import settings
from backend.orchestration.nodes import Nodes, Retrievers
from backend.orchestration.state import GraphRAGState


def build_workflow(retrievers: Retrievers, llm_client, gen_model: str, classifier=None):
    n = Nodes(retrievers, llm_client, gen_model, classifier)
    g = StateGraph(GraphRAGState)
    for name in ("entity_extractor", "strategy_selector", "vector_retriever", "graph_retriever", "evidence_fusion",
                 "answer_generator", "citation_validator", "evidence_expander"):
        g.add_node(name, getattr(n, name))
    g.set_entry_point("entity_extractor")
    for a, b in [("entity_extractor", "strategy_selector"), ("strategy_selector", "vector_retriever"),
                 ("vector_retriever", "graph_retriever"), ("graph_retriever", "evidence_fusion"),
                 ("evidence_fusion", "answer_generator"), ("answer_generator", "citation_validator"),
                 ("evidence_expander", "vector_retriever")]:
        g.add_edge(a, b)
    g.add_conditional_edges("citation_validator", n.needs_retry, {"retry": "evidence_expander", "done": END})
    return g.compile()


def run_workflow(app, question: str, user: dict, strategy: str = "hybrid", max_attempts: int | None = None) -> dict:
    """Run one question for an authenticated user (tenant and access level come from the user, not the question)."""
    state = app.invoke({"question": question, "user_id": user["user_id"], "tenant_id": user["tenant_id"],
                        "user_access": user["access_level"], "strategy": strategy, "attempt": 1,
                        "max_attempts": max_attempts or settings.max_attempts, "llm_calls": 0, "trace": []})
    ans = state["answer"]
    return {"answer": {"items": ans["items"], "count": ans["count"], "insufficient_evidence": ans["insufficient_evidence"]},
            "citations": state["citations"], "confidence": state["confidence"],
            "strategy": state["retrieval_strategy"], "query_type": state["query_type"], "attempts": state["attempt"], "llm_calls": state["llm_calls"],
            "entities": state["entities"], "trace": state["trace"],
            "evidence_counts": {"chunks": len(state["evidence"].chunks), "facts": len(state["evidence"].facts)}}
