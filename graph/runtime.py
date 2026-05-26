from __future__ import annotations

import time
from typing import Any, Callable

from monitoring.tracing import root_trace, state_delta


def build_node_summary(node_name: str, before: dict[str, Any], after: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    return {
        "node": node_name,
        "latency_ms": round(latency_ms, 2),
        "retry_count": after.get("retry_count", 0),
        "retrieved_count": len(after.get("retrieved_docs", [])),
        "filtered_count": len(after.get("filtered_docs", [])),
        "hallucination_score": after.get("hallucination_score"),
        "answer_quality_score": after.get("answer_quality_score"),
        "final_status": after.get("final_status"),
        "latest_log": after.get("correction_log", [])[-1] if after.get("correction_log") else "",
        "state_delta": state_delta(before, after),
    }


def stream_graph_execution(compiled_graph, initial_state: dict[str, Any]):
    final_state = dict(initial_state)
    stream = compiled_graph.stream(initial_state)
    with root_trace(
        name="agentic_rag_query",
        inputs={"query": initial_state.get("query"), "top_k": initial_state.get("top_k")},
        metadata={"graph": "langgraph", "mode": "stream"},
    ):
        while True:
            before_event = time.perf_counter()
            try:
                event = next(stream)
            except StopIteration:
                break
            latency_ms = (time.perf_counter() - before_event) * 1000
            node_name, next_state = next(iter(event.items()))
            before = dict(final_state)
            final_state = next_state
            yield build_node_summary(node_name, before, final_state, latency_ms), final_state


def execute_graph(compiled_graph, initial_state: dict[str, Any], on_node: Callable[[dict[str, Any]], None] | None = None):
    node_trace: list[dict[str, Any]] = []
    start = time.perf_counter()
    final_state = dict(initial_state)
    for summary, final_state in stream_graph_execution(compiled_graph, initial_state):
        node_trace.append(summary)
        if on_node:
            on_node(summary)
    total_latency_ms = (time.perf_counter() - start) * 1000
    return final_state, node_trace, total_latency_ms
