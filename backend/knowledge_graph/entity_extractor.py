"""Joint entity + relation extraction from one chunk with Gemini structured output."""
from backend.config import settings
from backend.knowledge_graph.extraction_schema import ALLOWED_TRIPLES, Extraction
from backend.knowledge_graph.provenance import provenance, validate_relation
from backend.llm.gemini_client import GeminiClient

MEANINGS = {
    "WORKS_IN": "employee works in department", "MEMBER_OF": "employee is a member of team",
    "WORKS_ON": "employee works on project", "MANAGES": "employee is the project manager of project",
    "REPORTS_TO": "employee reports to (is managed by) another employee", "OWNS": "team owns project",
    "PART_OF": "team is part of department", "USES": "project uses technology",
    "DEPENDS_ON": "project depends on system", "GOVERNED_BY": "project is governed by policy",
    "HAS_REQUIREMENT": "project has requirement", "HAS_RISK": "project has risk",
    "DISCUSSED_IN": "project was discussed in meeting", "DEVELOPED_BY": "technology/system was developed by team",
    "PRODUCED": "meeting produced decision", "AFFECTS": "decision affects project",
    "INFLUENCED_BY": "decision was influenced by policy",
    "SUPERSEDES": "newer policy version supersedes older policy version", "PROVIDES": "vendor provides system",
}


def _schema_text() -> str:
    return "\n".join(f"- {s} -[{r}]-> {t}   ({MEANINGS[r]})" for s, r, t in sorted(ALLOWED_TRIPLES, key=lambda x: (x[1], x[0])))


PROMPT = """You extract a knowledge graph from one chunk of an internal company document.

Allowed relationships (source type -[RELATION]-> target type). Use only these, in exactly this direction:
{schema}

Rules:
- Extract only relationships the text explicitly states. Do not infer, guess or complete the graph.
- Use names exactly as written. If the text gives an alias or code for an entity in parentheses (e.g. "Banking Application (BA-101)"), put the main name in `name` and the code in `aliases`. If only a code or short form is used, use it as the name.
- A Decision's name is its description. A Meeting's name is its title and its `date` is its date.
- Do not extract document status, designations, report dates or other attributes.
- `valid_from`: the ISO date a relationship starts, only when the text says so (e.g. "since 2025-03-01", "effective 2026-02-09", a roster 'since' column). `valid_to`: only when the text says it ended.
- A change notice such as "Effective D, ownership of P moves from team A to team B" is two relationships: A -[OWNS]-> P with valid_to=D, and B -[OWNS]-> P with valid_from=D. Likewise for project managers (MANAGES) and team membership (MEMBER_OF).
- "This version supersedes version X of the <title>": source is the Policy named in the document title with its version, target is the same Policy title with version X.
- A roster row (employee; designation; department; team; since) gives WORKS_IN and MEMBER_OF, both starting at 'since'.
- `evidence` must be a short quote copied verbatim from the text.

Document: "{title}" (type: {dtype}, dated {date})

Chunk text:
---
{text}
---"""


class EntityExtractor:
    def __init__(self, client: GeminiClient | None = None, model: str | None = None):
        self.client = client or GeminiClient()
        self.model = model or settings.llm_fast_model

    def extract(self, chunk: dict) -> dict:
        """chunk: chunk_id, document_id, text, doc_title, doc_type, doc_date, tenant_id, access_level."""
        prompt = PROMPT.format(schema=_schema_text(), title=chunk["doc_title"], dtype=chunk["doc_type"],
                               date=chunk["doc_date"], text=chunk["text"])
        result = self.client.structured(prompt, Extraction, model=self.model)
        stats = {"raw": len(result.relationships), "ok": 0, "flipped": 0, "dropped_invalid_types": 0,
                 "dropped_ungrounded": 0, "dropped_bad_dates": 0}
        kept = []
        for rel in result.relationships:
            v, status = validate_relation(rel, chunk["text"])
            stats[status] += 1
            if v is not None:
                kept.append(provenance(v, chunk, self.model))
        return {"chunk_id": chunk["chunk_id"], "document_id": chunk["document_id"], "relations": kept, "stats": stats}
