from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Any

from langsmith import trace, traceable
from shared.logging_utils import get_logger

logger = get_logger(__name__)


def is_langsmith_enabled() -> bool:
    return os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true" and bool(os.getenv("LANGCHAIN_API_KEY"))


def traceable_function(run_type: str, name: str):
    return traceable(run_type=run_type, name=name, metadata={"component": "agentic-rag"})


def estimated_token_count(text: str | None) -> int:
    if not text:
        return 0
    return len(text.split())


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = {
        "gpt-4o-mini": (0.00015 / 1000, 0.0006 / 1000),
        "gpt-4.1-mini": (0.0004 / 1000, 0.0016 / 1000),
    }
    prompt_rate, completion_rate = pricing.get(model, (0.0, 0.0))
    return round(prompt_tokens * prompt_rate + completion_tokens * completion_rate, 8)


def state_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": state.get("query"),
        "rewritten_query": state.get("rewritten_query"),
        "retrieved_count": len(state.get("retrieved_docs", [])),
        "filtered_count": len(state.get("filtered_docs", [])),
        "generated_answer_present": bool(state.get("generated_answer")),
        "cited_sources_count": len(state.get("cited_sources", [])),
        "relevance_scores_count": len(state.get("relevance_scores", [])),
        "hallucination_score": state.get("hallucination_score"),
        "answer_quality_score": state.get("answer_quality_score"),
        "retry_count": state.get("retry_count"),
        "final_status": state.get("final_status"),
        "correction_log_size": len(state.get("correction_log", [])),
    }


def state_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_snapshot = state_snapshot(before)
    after_snapshot = state_snapshot(after)
    return {key: after_snapshot[key] for key in after_snapshot if before_snapshot.get(key) != after_snapshot.get(key)}


@contextmanager
def traced_span(name: str, payload: dict | None = None):
    start = time.perf_counter()
    logger.info("Span start: %s | payload=%s", name, payload or {})
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        logger.info("Span end: %s | latency_ms=%.2f", name, elapsed)


@contextmanager
def root_trace(name: str, inputs: dict[str, Any], metadata: dict[str, Any] | None = None):
    with trace(name=name, run_type="chain", inputs=inputs, metadata=metadata or {"component": "agentic-rag"}):
        yield
