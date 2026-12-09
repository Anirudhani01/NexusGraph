"""Neo4j schema: node labels, id properties, constraints and indexes."""
from neo4j import GraphDatabase

from backend.config import settings

# label -> unique id property
NODE_ID_PROPS = {
    "Employee": "employee_id",
    "Department": "department_id",
    "Team": "team_id",
    "Project": "project_id",
    "Document": "document_id",
    "Chunk": "chunk_id",
    "Technology": "technology_id",
    "System": "system_id",
    "Policy": "policy_id",
    "Meeting": "meeting_id",
    "Decision": "decision_id",
    "Requirement": "requirement_id",
    "Risk": "risk_id",
    "Vendor": "vendor_id",
}

# Relationship types (source, type, target). Time-varying edges carry
# valid_from / valid_to; every edge carries tenant_id and access_level.
RELATIONSHIPS = [
    ("Employee", "WORKS_IN", "Department"),
    ("Employee", "MEMBER_OF", "Team"),
    ("Employee", "WORKS_ON", "Project"),
    ("Employee", "MANAGES", "Project"),
    ("Employee", "REPORTS_TO", "Employee"),
    ("Team", "OWNS", "Project"),
    ("Team", "PART_OF", "Department"),
    ("Project", "USES", "Technology"),
    ("Project", "DEPENDS_ON", "System"),
    ("Project", "GOVERNED_BY", "Policy"),
    ("Project", "HAS_REQUIREMENT", "Requirement"),
    ("Project", "HAS_RISK", "Risk"),
    ("Project", "DISCUSSED_IN", "Meeting"),
    ("Technology", "DEVELOPED_BY", "Team"),
    ("System", "DEVELOPED_BY", "Team"),
    ("Meeting", "PRODUCED", "Decision"),
    ("Decision", "AFFECTS", "Project"),
    ("Decision", "INFLUENCED_BY", "Policy"),
    ("Policy", "SUPERSEDES", "Policy"),
    ("Vendor", "PROVIDES", "System"),
    ("Document", "HAS_CHUNK", "Chunk"),
    ("Chunk", "MENTIONS", "*"),  # any entity label
]
REL_TYPES = sorted({r[1] for r in RELATIONSHIPS})


def schema_statements() -> list[str]:
    stmts = []
    for label, prop in NODE_ID_PROPS.items():
        stmts.append(
            f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
        )
    stmts.append(
        "CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS FOR (c:Chunk) ON c.embedding "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {settings.embedding_dim}, "
        "`vector.similarity_function`: 'cosine'}}"
    )
    stmts.append("CREATE INDEX chunk_tenant IF NOT EXISTS FOR (c:Chunk) ON (c.tenant_id)")
    return stmts


def apply_schema(driver=None):
    own = driver is None
    driver = driver or GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password)
    )
    try:
        with driver.session() as s:
            for stmt in schema_statements():
                s.run(stmt)
    finally:
        if own:
            driver.close()


if __name__ == "__main__":
    apply_schema()
    print(f"Applied {len(schema_statements())} schema statements.")
