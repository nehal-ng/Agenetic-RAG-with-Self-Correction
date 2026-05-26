from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    answer: str
    cited_sources: list[str]
    final_status: str
    retry_count: int
    correction_log: list[str]
    node_trace: list[dict]
    hallucination_score: float | None
    answer_quality_score: float | None
    latency_ms: float


class IngestResponse(BaseModel):
    chunks_indexed: int
    status: str
