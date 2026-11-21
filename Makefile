.PHONY: install test lint db ingest bench-retrieval mcp-core mcp-orders chat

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

bench-retrieval:
	python benchmarks/retrieval/compare_backends.py --backends $${BACKENDS:-memory}

mcp-core:
	python -m finagent.mcp_servers.core_banking

mcp-orders:
	python -m finagent.mcp_servers.orders

chat:
	python -m finagent.cli --customer $${CUSTOMER:-C001}
