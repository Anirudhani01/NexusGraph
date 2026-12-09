.PHONY: up down test schema data prose ingest extract resolve
up:
	docker-compose up -d
down:
	docker-compose down
schema:
	uv run python -m backend.knowledge_graph.schema
test:
	uv run pytest -m "not integration"
data:
	uv run python -m data_generation.world_generator
	uv run python -m data_generation.document_generator
	uv run python -m data_generation.question_generator
prose:
	uv run python -m data_generation.prose_rewriter
ingest:
	uv run python -m backend.ingestion.ingestion_pipeline
extract:
	uv run python -m backend.knowledge_graph.run_extraction --split all --workers 3
resolve:
	uv run python -m backend.knowledge_graph.run_resolution
