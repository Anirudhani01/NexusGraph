"""FastAPI app. Run: uv run uvicorn backend.main:app --reload"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.chat import router as chat_router


def _default_workflow():
    from backend.config import settings
    from backend.knowledge_graph.graph_builder import get_driver
    from backend.llm.gemini_client import GeminiClient
    from backend.llm.groq_client import GroqClient
    from backend.orchestration.nodes import DbRetrievers
    from backend.orchestration.workflow import build_workflow
    client, model = (GroqClient(), settings.groq_model) if settings.generation_provider == "groq" \
        else (GeminiClient(), settings.llm_generation_model)
    return build_workflow(DbRetrievers(get_driver()), client, model)


def create_app(workflow=None) -> FastAPI:
    """`workflow` can be injected (tests); otherwise it is built at startup from Neo4j and the configured LLM."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.workflow is None:
            app.state.workflow = _default_workflow()
        yield

    app = FastAPI(title="NexusGraph", version="0.1.0", lifespan=lifespan)
    app.state.workflow = workflow
    app.include_router(chat_router)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
