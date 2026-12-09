"""Vector retrieval over Chunk nodes with tenant and access filtering inside the query.

Neo4j 5.x vector search has no pre-filter, so we over-fetch (k * oversample) nearest chunks and
filter in the same Cypher statement. Evidence is never returned to the caller unfiltered.
"""
from backend.ingestion.embeddings import embed_query

ACCESS_CYPHER = "CASE c.access_level WHEN 'public' THEN 0 WHEN 'internal' THEN 1 ELSE 2 END"

QUERY = f"""
CALL db.index.vector.queryNodes('chunk_embeddings', $fetch, $vec) YIELD node AS c, score
WHERE c.tenant_id = $tenant AND {ACCESS_CYPHER} <= $max_rank
MATCH (d:Document)-[:HAS_CHUNK]->(c)
RETURN c.chunk_id AS chunk_id, c.text AS text, c.section AS section, c.page AS page,
       d.document_id AS document_id, d.title AS title, d.date AS date, score
ORDER BY score DESC LIMIT $k
"""
RANK = {"public": 0, "internal": 1, "confidential": 2}


def vector_search(driver, question: str, k: int = 10, tenant_id: str = "acme",
                  access_level: str = "internal", oversample: int = 10) -> list[dict]:
    with driver.session() as s:
        rows = s.run(QUERY, vec=embed_query(question), fetch=k * oversample, tenant=tenant_id,
                     max_rank=RANK[access_level], k=k)
        return [dict(r) for r in rows]
