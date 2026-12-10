.PHONY: install test lint db ingest bench-retrieval mcp-core mcp-orders chat api ui web up redteam promptfoo garak eval eval-all taxonomy

install:
	pip install -e ".[dev,api,llm]"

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

api:
	uvicorn finagent.api.main:app --reload --port 8000

ui:
	FINAGENT_API_URL=http://localhost:8000 streamlit run ui/streamlit_app.py

web:
	cd frontend && npm install && npm run dev

up:
	docker compose up --build

redteam:
	python redteam/build_attacks.py
	python redteam/run_redteam.py --provider $${PROVIDER:-mock}

promptfoo:
	npx promptfoo@latest eval -c redteam/promptfoo/promptfooconfig.yaml

garak:
	./redteam/garak/run_garak.sh

eval:
	python eval/run_eval.py --providers $${PROVIDER:-mock}

eval-all:
	python eval/run_eval.py --providers azure_openai,gemini,claude --ragas --judge $${JUDGE:-azure_openai}

taxonomy:
	for p in $${PROVIDERS:-mock azure_openai gemini claude}; do \
		[ -f eval/results/$$p.json ] && python eval/analyze_traces.py --provider $$p; \
	done; true
