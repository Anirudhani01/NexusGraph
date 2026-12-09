"""Provenance and grounding for extracted relationships.

confidence is a *grounding heuristic*, not a calibrated probability:
  0.2 + 0.3 (source name appears in the chunk) + 0.3 (target name appears) + 0.2 (evidence quote is verbatim)
Relations whose endpoints are not grounded in the chunk are rejected before this point.
"""
import re
from datetime import datetime, timezone

from backend.knowledge_graph.extraction_schema import ALLOWED_TRIPLES, Relation

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _grounded(ref, chunk_norm: str) -> bool:
    return any(norm_text(n) and norm_text(n) in chunk_norm for n in [ref.name, *ref.aliases])


def validate_relation(rel: Relation, chunk_text: str) -> tuple[Relation | None, str]:
    """Return (relation, status) where status is ok|flipped or the reason it was dropped."""
    chunk_norm = norm_text(chunk_text)
    status = "ok"
    s, r, t = rel.source.type, rel.relation, rel.target.type
    if (s, r, t) not in ALLOWED_TRIPLES:
        if (t, r, s) in ALLOWED_TRIPLES:  # model reversed the direction of an otherwise valid relation
            rel = rel.model_copy(update={"source": rel.target, "target": rel.source})
            status = "flipped"
        else:
            return None, "dropped_invalid_types"
    if not (_grounded(rel.source, chunk_norm) and _grounded(rel.target, chunk_norm)):
        return None, "dropped_ungrounded"
    updates = {k: None for k in ("valid_from", "valid_to") if getattr(rel, k) and not ISO.match(getattr(rel, k))}
    if updates:
        rel = rel.model_copy(update=updates)
    if rel.valid_from and rel.valid_to and rel.valid_from > rel.valid_to:
        return None, "dropped_bad_dates"
    return rel, status


def provenance(rel: Relation, chunk: dict, model: str) -> dict:
    chunk_norm = norm_text(chunk["text"])
    conf = (0.2 + 0.3 * _grounded(rel.source, chunk_norm) + 0.3 * _grounded(rel.target, chunk_norm)
            + 0.2 * (norm_text(rel.evidence) in chunk_norm and bool(rel.evidence.strip())))
    now = datetime.now(timezone.utc).isoformat()
    return {
        "source": rel.source.model_dump(), "relation": rel.relation, "target": rel.target.model_dump(),
        "valid_from": rel.valid_from, "valid_to": rel.valid_to,
        "confidence": round(conf, 2), "evidence": rel.evidence,
        "source_chunk_id": chunk["chunk_id"], "source_document_id": chunk["document_id"],
        "observed_at": chunk["doc_date"], "extraction_method": f"llm:{model}",
        "tenant_id": chunk["tenant_id"], "access_level": chunk["access_level"],
        "created_at": now, "updated_at": now,
    }
