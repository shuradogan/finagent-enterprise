.PHONY: install test lint db

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

db:
	docker compose up -d postgres
