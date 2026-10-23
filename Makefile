.PHONY: install test lint db ingest

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

db:
	docker compose up -d postgres

ingest:
	python -m finagent.rag.ingest --backend $${VECTOR_BACKEND:-pgvector}
