"""Structured output the LLM must produce, plus the allowed (source, relation, target) triples."""
from typing import Literal

from pydantic import BaseModel, Field

from backend.knowledge_graph.schema import RELATIONSHIPS

EntityType = Literal["Employee", "Department", "Team", "Project", "Technology", "System", "Policy",
                     "Meeting", "Decision", "Requirement", "Risk", "Vendor"]

# structural relations (Document/Chunk) are created by ingestion, not extracted
ALLOWED_TRIPLES = {(s, r, t) for s, r, t in RELATIONSHIPS if s not in ("Document", "Chunk") and t != "*"}
RELATION_NAMES = sorted({r for _, r, _ in ALLOWED_TRIPLES})
RelationType = Literal[tuple(RELATION_NAMES)]  # type: ignore[valid-type]


class EntityRef(BaseModel):
    type: EntityType
    name: str = Field(description="Name exactly as written in the text. For a Decision use its description; for a Meeting its title.")
    aliases: list[str] = Field(default_factory=list, description="Other names/codes given for the same entity in the text, e.g. 'BA-101'.")
    version: str | None = Field(default=None, description="Version if stated (Policy/Technology), e.g. '2.0'.")
    date: str | None = Field(default=None, description="ISO date (YYYY-MM-DD) for a Meeting.")


class Relation(BaseModel):
    source: EntityRef
    relation: RelationType
    target: EntityRef
    valid_from: str | None = Field(default=None, description="ISO date this relationship starts, only if the text states it.")
    valid_to: str | None = Field(default=None, description="ISO date this relationship ends, only if the text states it.")
    evidence: str = Field(description="Short quote copied verbatim from the text that states this relationship.")


class Extraction(BaseModel):
    relationships: list[Relation] = Field(default_factory=list)
