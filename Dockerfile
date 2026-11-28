FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[llm,pgvector,azure-search,api,voice,ui]"

COPY data ./data
COPY ui ./ui
ENV FINAGENT_DATA_DIR=/app/data

RUN useradd -m finagent && mkdir -p /app/traces && chown -R finagent /app
USER finagent

EXPOSE 8000
CMD ["uvicorn", "finagent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
