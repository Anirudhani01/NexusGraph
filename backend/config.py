from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_tpm_limit: int = 8000  # free-tier tokens per minute
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "nexusgraph-dev"
    neo4j_test_uri: str = "bolt://localhost:7688"
    llm_fast_model: str = "gemini-3.5-flash-lite"
    llm_strong_model: str = "gemini-3.5-flash"
    generation_provider: str = "groq"  # answers for every system under evaluation (same model for all)
    llm_generation_model: str = "gemini-3.5-flash"  # only if generation_provider == "gemini" (free tier: 20 req/day!)
    today: str = "2026-12-09"  # the corpus "now"; "currently" means as of this date
    retrieval_k: int = 10
    graph_max_hops: int = 3
    graph_max_facts: int = 80
    hybrid_chunks: int = 5   # B3 budget: 5 chunks + 40 facts keeps total context comparable to B1/B2
    hybrid_facts: int = 40
    max_attempts: int = 2    # workflow: first try + at most one wider retry (bounded LLM calls)
    # dev API tokens -> user; override with API_USERS (JSON) in .env. Access level comes from here, never from a request.
    api_users: str = (
        '{"dev-public": {"user_id": "public-user", "tenant_id": "acme", "access_level": "public"},'
        ' "dev-internal": {"user_id": "internal-user", "tenant_id": "acme", "access_level": "internal"},'
        ' "dev-confidential": {"user_id": "confidential-user", "tenant_id": "acme", "access_level": "confidential"}}'
    )
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    chunk_max_tokens: int = 700
    chunk_overlap_tokens: int = 100
    chunk_min_tokens: int = 60
    llm_cache_dir: str = ".cache/llm"
    llm_min_interval_s: float = 0.2  # simple rate limit between calls
    gemini_rpm: float = 13  # free tier allows 15 requests/minute per model; stay under it
    llm_max_retries: int = 5


settings = Settings()
