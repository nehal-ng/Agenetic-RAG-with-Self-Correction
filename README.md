# Agentic RAG with Self-Correction

This project is a legal QA system built around a LangGraph self-correction loop. It ingests a legal corpus, performs hybrid retrieval with ChromaDB plus BM25, grades retrieved evidence, rewrites weak queries, and either returns a cited answer or a bounded low-confidence response.

## Why This Project Exists

Most small RAG demos stop at "retrieve a few chunks and answer." This project is an attempt to build the next step up:
- detect weak retrieval instead of blindly trusting the first pass
- retry with a rewritten legal query when evidence looks weak
- score groundedness and answer quality before finalizing
- return a bounded low-confidence response instead of pretending certainty

The project demonstrates a complete AI engineering workflow: retrieval, grading, correction, evaluation, and deployment in one repo.

## Current Status

- The project works end to end on a local Ollama-compatible setup and also has a verified Docker Compose stack.
- The corpus currently has 12 legal source files under `data/corpus`, chunked into 37 indexed passages.
- The benchmark uses 36 curated legal questions from `evaluation/benchmarks/curated_legal_qa.json`.
- The latest local benchmark shows category-level variation across the expanded legal set.

Latest benchmark snapshot from `evaluation/results/eval_report.md`:

| System | Answer Overlap F1 | Citation Precision | Citation Recall | Retrieval Recall | Low Confidence Rate | Avg Retries | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline RAG | 0.1941 | 0.9306 | 1.0000 | 1.0000 | 0.0000 | 0.00 | 0.6234 |
| Agentic RAG | 0.2144 | 0.9444 | 0.9722 | 1.0000 | 0.0556 | 0.17 | 0.6284 |

Category-level view from the same benchmark:

| Category | Questions | Baseline Composite | Agentic Composite | Delta |
|---|---:|---:|---:|---:|
| administrative_law | 6 | 0.6174 | 0.5625 | -0.0549 |
| civil_procedure | 3 | 0.6160 | 0.6160 | +0.0000 |
| constitutional_law | 10 | 0.6333 | 0.6536 | +0.0203 |
| contract_law | 6 | 0.5983 | 0.6216 | +0.0233 |
| criminal_law | 11 | 0.6335 | 0.6487 | +0.0152 |

## Measurable Outcomes

- End-to-end system built across backend, retrieval, evaluation, frontend, and Docker deployment.
- `29` automated tests passing with `83.72%` total coverage.
- Docker Compose stack verified end to end with frontend, API, and Chroma running together.
- Local benchmark expanded from `18` to `36` curated questions across `5` legal categories.
- Agentic RAG improved overall composite score from `0.6234` to `0.6284` on the latest 36-question benchmark.
- Agentic RAG improved answer overlap F1 from `0.1941` to `0.2144`.
- Hard low-confidence queries such as bail, FIR registration, and nemo judex prompts were improved through doctrine-aware retrieval and grounded answer fallback logic.

## Example Improvements

- `Article 21 constitutional query`: the agentic path narrowed the answer to the constitutional liberty source.
- `Specific performance vs damages`: the agentic path focused on the remedy-specific source.
- `Anticipatory bail`: the agentic path cited the pre-arrest protection source without mixing adjacent bail concepts.

## Architecture

```text
User Query
   |
   v
FastAPI /query
   |
   v
LangGraph StateGraph
   |
   +--> retrieve --> grade_documents --> generate --> grade_hallucination --> grade_answer_quality --> finalize
   |          ^                |                    |                           |
   |          |                |                    |                           |
   |          +------ rewrite_query <--------------+---------------------------+
   |
   +--> low_confidence
```

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph |
| Backend | FastAPI + Uvicorn |
| Retrieval | ChromaDB + BM25 |
| Embeddings | local sentence-transformers |
| Local LLM | Ollama |
| Evaluation | local curated benchmark by default, optional RAGAS path |
| Frontend | React + Vite + Tailwind + Recharts |
| Observability | structured logging + LangSmith-compatible tracing hooks |
| Testing | pytest + httpx |
| Deployment | Docker + docker-compose assets |

## Local Setup

1. Use Python 3.11+.
2. Copy `.env.example` to `.env`.
3. Install backend dependencies:

```bash
pip install -e .[dev]
```

4. Install Ollama, pull the model, and keep Ollama running:

```bash
ollama pull qwen2.5:0.5b
ollama serve
```

5. Install frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

6. Build the local index:

```bash
python scripts/bootstrap.py
```

The project auto-loads `.env` from the repository root, so API runs, eval runs, and scripts use the same configuration.

## Exact Runbook

Start the API:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the frontend in another terminal:

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Sample query:

```bash
curl -X POST http://127.0.0.1:8000/query ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"What principle guides bail in non-bailable offences?\",\"top_k\":5}"
```

Run tests:

```bash
python -m pytest
```

Rebuild the index after changing the corpus or switching embedding mode:

```bash
python scripts/bootstrap.py
```

Run the local benchmark:

```bash
python -c "from evaluation.run_eval import render_eval_report; print(render_eval_report())"
```

Artifacts written by the benchmark:
- `evaluation/results/eval_report.md`
- `evaluation/results/eval_details.json`

## Docker

Docker assets are under `docker/`:
- `docker/docker-compose.yml`
- `docker/Dockerfile`
- `docker/Dockerfile.frontend`

Expected startup command:

```bash
cd docker
docker compose up --build
```

Expected ports:
- API: `8000`
- Frontend: `3000`
- ChromaDB: `8001`

Status:
- The compose files are prepared and the stack has been verified end to end on this machine.

## Evaluation Modes

Default local mode:
- Provider: `ollama`
- Benchmark: curated local benchmark
- No paid OpenAI credits required

Optional live RAGAS mode:
- Set `EVAL_USE_RAGAS=true`
- Keep `AGENTIC_RAG_USE_HEURISTICS=false`
- Use either a working OpenAI key or a stronger local model setup

## Performance Notes

Current pattern:
- Agentic RAG is strongest when the retrieval pass needs citation narrowing or doctrine disambiguation.
- The main remaining weak spots are conservative low-confidence exits and some administrative-law / privacy-safeguard prompts on the larger benchmark.

## Known Gaps

- The corpus is still relatively small and curated for demonstration.
- The benchmark should be expanded further for broader coverage.
- Some low-confidence exits remain in local Ollama mode.
- Hugging Face may print an unauthenticated warning the first time the embedding model is loaded.
