from __future__ import annotations

from graph.state import AgentState
from shared.config import get_config


def route_after_document_grading(state: AgentState) -> str:
    config = get_config()
    if len(state["filtered_docs"]) == 0:
        if state["retry_count"] >= config.agent.max_retries:
            return "low_confidence"
        return "rewrite_query"
    return "generate"


def route_after_hallucination_check(state: AgentState) -> str:
    config = get_config()
    score = state["hallucination_score"] or 0.0
    if score < config.graders.hallucination_threshold:
        # Local-model answers can still be usable when groundedness is only slightly below threshold.
        if score >= max(0.6, config.graders.hallucination_threshold - 0.2) and state["filtered_docs"]:
            return "grade_answer_quality"
        if state["retry_count"] >= config.agent.max_retries:
            return "low_confidence"
        return "rewrite_query"
    return "grade_answer_quality"


def route_after_answer_quality_check(state: AgentState) -> str:
    config = get_config()
    score = state["answer_quality_score"] or 0.0
    if score < config.graders.answer_quality_threshold:
        # If we already have focused evidence and a minimally on-topic answer, prefer returning it over looping into noise.
        if score >= max(0.45, config.graders.answer_quality_threshold - 0.15) and state["cited_sources"]:
            return "finalize"
        if state["retry_count"] >= config.agent.max_retries:
            return "low_confidence"
        return "rewrite_query"
    return "finalize"
