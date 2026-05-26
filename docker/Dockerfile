FROM python:3.11-slim AS builder
WORKDIR /app
COPY pyproject.toml README.md ./
COPY api ./api
COPY config ./config
COPY evaluation ./evaluation
COPY generator ./generator
COPY graders ./graders
COPY graph ./graph
COPY ingestion ./ingestion
COPY monitoring ./monitoring
COPY retrieval ./retrieval
COPY rewriter ./rewriter
COPY shared ./shared
COPY data ./data
RUN pip install --upgrade pip && pip install .

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /usr/local /usr/local
COPY api ./api
COPY config ./config
COPY evaluation ./evaluation
COPY generator ./generator
COPY graders ./graders
COPY graph ./graph
COPY ingestion ./ingestion
COPY monitoring ./monitoring
COPY retrieval ./retrieval
COPY rewriter ./rewriter
COPY shared ./shared
COPY data ./data
COPY pyproject.toml README.md ./
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
