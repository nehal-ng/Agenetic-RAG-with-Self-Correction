from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel
from shared.environment import load_environment


class LlmSettings(BaseModel):
    model: str
    temperature: float
    max_tokens: int


class EmbeddingSettings(BaseModel):
    model: str
    chunk_size: int
    chunk_overlap: int
    semantic_similarity_threshold: float


class RetrievalSettings(BaseModel):
    top_k: int
    hybrid_alpha: float
    rrf_k: int


class GraderSettings(BaseModel):
    relevance_threshold: float
    hallucination_threshold: float
    answer_quality_threshold: float


class AgentSettings(BaseModel):
    max_retries: int
    low_confidence_message: str


class PathSettings(BaseModel):
    chroma_dir: str
    bm25_dir: str
    metrics_file: str
    eval_dataset: str


class MonitoringSettings(BaseModel):
    enable_langsmith: bool


class AppConfig(BaseModel):
    llm: LlmSettings
    embedding: EmbeddingSettings
    retrieval: RetrievalSettings
    graders: GraderSettings
    agent: AgentSettings
    paths: PathSettings
    monitoring: MonitoringSettings


ROOT_DIR = Path(__file__).resolve().parents[1]
load_environment()


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    raw = yaml.safe_load((ROOT_DIR / "config" / "settings.yaml").read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)
