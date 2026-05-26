from __future__ import annotations

from typing import Optional, TypedDict


class AgentState(TypedDict):
    query: str
    top_k: int
    rewritten_query: Optional[str]
    retrieved_docs: list[dict]
    filtered_docs: list[dict]
    generated_answer: Optional[str]
    cited_sources: list[str]
    relevance_scores: list[float]
    hallucination_score: Optional[float]
    answer_quality_score: Optional[float]
    retry_count: int
    correction_log: list[str]
    final_status: str
