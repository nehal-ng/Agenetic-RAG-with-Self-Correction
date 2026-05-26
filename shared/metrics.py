from __future__ import annotations

from pathlib import Path

from shared.config import ROOT_DIR, get_config
from shared.logging_utils import read_json, write_json


def _metrics_path() -> Path:
    return ROOT_DIR / get_config().paths.metrics_file


def ensure_metrics() -> dict:
    path = _metrics_path()
    payload = read_json(
        path,
        {
            "total_queries": 0,
            "total_retries": 0,
            "low_confidence_responses": 0,
            "latencies_ms": [],
            "hallucination_scores": [],
            "answer_quality_scores": [],
            "query_volume": [],
        },
    )
    write_json(path, payload)
    return payload


def record_query_metrics(*, latency_ms: float, retry_count: int, status: str, hallucination_score: float | None, answer_quality_score: float | None) -> None:
    payload = ensure_metrics()
    payload["total_queries"] += 1
    payload["total_retries"] += retry_count
    if status != "success":
        payload["low_confidence_responses"] += 1
    payload["latencies_ms"].append(latency_ms)
    if hallucination_score is not None:
        payload["hallucination_scores"].append(hallucination_score)
    if answer_quality_score is not None:
        payload["answer_quality_scores"].append(answer_quality_score)
    payload["query_volume"].append(payload["total_queries"])
    write_json(_metrics_path(), payload)


def summarize_metrics() -> dict:
    payload = ensure_metrics()
    total_queries = max(payload["total_queries"], 1)
    latencies = payload["latencies_ms"]
    hallucinations = payload["hallucination_scores"]
    qualities = payload["answer_quality_scores"]
    return {
        "total_queries": payload["total_queries"],
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "retry_rate": round(payload["total_retries"] / total_queries, 3),
        "low_confidence_rate": round(payload["low_confidence_responses"] / total_queries, 3),
        "average_hallucination_score": round(sum(hallucinations) / len(hallucinations), 3) if hallucinations else 0.0,
        "average_answer_quality_score": round(sum(qualities) / len(qualities), 3) if qualities else 0.0,
        "query_volume": payload["query_volume"],
    }

