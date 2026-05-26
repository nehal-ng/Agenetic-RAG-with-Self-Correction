from __future__ import annotations

import os

from monitoring.tracing import traceable_function
from shared.legal_terms import rewrite_terms_for_query
from shared.llm import active_llm_provider, prompt_text
from shared.logging_utils import get_logger

logger = get_logger(__name__)


def _use_model_rewrites() -> bool:
    return os.getenv("AGENTIC_RAG_USE_MODEL_REWRITES", "false").lower() == "true"


@traceable_function(run_type="tool", name="rewrite_query")
def rewrite_query(original_query: str, failed_reason: str, retry_count: int) -> str:
    additions = rewrite_terms_for_query(original_query)
    if not additions:
        additions = ["legal principles", "statutory interpretation", "binding rule", "controlling factors"]
    fallback = f"{original_query} {' '.join(additions)}"
    if active_llm_provider() == "ollama" and not _use_model_rewrites():
        logger.info("Retry %s query rewrite: using deterministic fallback for '%s'", retry_count, original_query)
        return fallback
    prompt = (
        "The following query failed to retrieve relevant documents. "
        f"Reason: {failed_reason}. Rewrite the query to be more specific, use legally precise terminology, and improve retrieval. "
        f"Original query: {original_query}. Return only the rewritten query as a plain string."
    )
    rewritten = prompt_text(prompt, fallback).strip()
    logger.info("Retry %s query rewrite: '%s' -> '%s'", retry_count, original_query, rewritten)
    return rewritten or fallback
