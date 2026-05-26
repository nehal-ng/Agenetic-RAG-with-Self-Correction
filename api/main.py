from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse

from api.schemas import IngestResponse, QueryRequest, QueryResponse
from evaluation.run_eval import build_eval_dataset_if_missing
from graph.builder import build_graph
from graph.runtime import execute_graph, stream_graph_execution
from ingestion.chunker import semantic_chunk
from ingestion.indexer import build_index
from ingestion.loader import load_inputs
from shared.config import ROOT_DIR, get_config
from shared.logging_utils import get_logger
from shared.metrics import ensure_metrics, record_query_metrics, summarize_metrics

logger = get_logger(__name__)
graph = build_graph()


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_metrics()
    build_eval_dataset_if_missing()
    yield


app = FastAPI(title="Agentic RAG with Self-Correction", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, latency)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _initial_state(query: str) -> dict:
    return {
        "query": query,
        "top_k": get_config().retrieval.top_k,
        "rewritten_query": None,
        "retrieved_docs": [],
        "filtered_docs": [],
        "generated_answer": None,
        "cited_sources": [],
        "relevance_scores": [],
        "hallucination_score": None,
        "answer_quality_score": None,
        "retry_count": 0,
        "correction_log": [],
        "final_status": "in_progress",
    }


def _build_query_response(result: dict, node_trace: list[dict], latency_ms: float) -> QueryResponse:
    return QueryResponse(
        answer=result["generated_answer"] or "",
        cited_sources=result["cited_sources"],
        final_status=result["final_status"],
        retry_count=result["retry_count"],
        correction_log=result["correction_log"],
        node_trace=node_trace,
        hallucination_score=result["hallucination_score"],
        answer_quality_score=result["answer_quality_score"],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest):
    initial_state = _initial_state(payload.query)
    initial_state["top_k"] = payload.top_k or get_config().retrieval.top_k
    result, node_trace, latency_ms = execute_graph(graph, initial_state)
    record_query_metrics(
        latency_ms=latency_ms,
        retry_count=result["retry_count"],
        status=result["final_status"],
        hallucination_score=result["hallucination_score"],
        answer_quality_score=result["answer_quality_score"],
    )
    return _build_query_response(result, node_trace, latency_ms)


@app.get("/query/stream")
def query_stream(query: str, top_k: int | None = None):
    def event_generator():
        initial_state = _initial_state(query)
        initial_state["top_k"] = top_k or get_config().retrieval.top_k
        node_trace: list[dict] = []
        start = time.perf_counter()
        result = dict(initial_state)
        for summary, result in stream_graph_execution(graph, initial_state):
            node_trace.append(summary)
            yield f"event: node\ndata: {json.dumps(summary)}\n\n"
        latency_ms = (time.perf_counter() - start) * 1000
        record_query_metrics(
            latency_ms=latency_ms,
            retry_count=result["retry_count"],
            status=result["final_status"],
            hallucination_score=result["hallucination_score"],
            answer_quality_score=result["answer_quality_score"],
        )
        final_payload = _build_query_response(result, node_trace, latency_ms).model_dump()
        yield f"event: final\ndata: {json.dumps(final_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile | None = File(default=None), url: str | None = None):
    if not file and not url:
        raise HTTPException(status_code=400, detail="Provide either a file or a url")

    file_paths = []
    if file:
        target_dir = ROOT_DIR / "data" / "uploads"
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / file.filename
        target_path.write_bytes(await file.read())
        file_paths.append(str(target_path))

    raw_docs = load_inputs(paths=file_paths, url=url)
    chunks = semantic_chunk(raw_docs)
    build_index(chunks)
    return IngestResponse(chunks_indexed=len(chunks), status="success")


@app.get("/health")
def health():
    config = get_config()
    chroma_dir = ROOT_DIR / config.paths.chroma_dir
    bm25_file = ROOT_DIR / config.paths.bm25_dir / "bm25.json"
    return {
        "status": "ok",
        "config": config.model_dump(),
        "index_present": chroma_dir.exists() and bm25_file.exists(),
        "workspace_root": str(ROOT_DIR),
    }


@app.get("/metrics")
def metrics():
    return summarize_metrics()
