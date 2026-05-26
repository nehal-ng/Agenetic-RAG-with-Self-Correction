from __future__ import annotations

import json

from monitoring.tracing import traceable_function
from shared.config import get_config
from shared.llm import heuristic_relevance, prompt_json
from shared.logging_utils import get_logger
from shared.models import GradeResult

logger = get_logger(__name__)


@traceable_function(run_type="tool", name="grade_relevance")
def grade_relevance(query: str, document: str) -> GradeResult:
    config = get_config()
    prompt = (
        "Given this query and document, score the document's relevance to the query on a scale of 0.0 to 1.0. "
        "Return only a JSON object: {\"score\": float, \"reason\": str}\n\n"
        f"Query: {query}\n\nDocument:\n{document}"
    )
    try:
        payload = prompt_json(prompt, heuristic_relevance(query, document))
        score = float(payload.get("score", 0.0))
        reason = str(payload.get("reason", "unknown"))
        return GradeResult(score=score, passed=score >= config.graders.relevance_threshold, reason=reason)
    except Exception as exc:
        logger.exception("Relevance grader failed: %s", exc)
        return GradeResult(score=0.0, passed=False, reason="grader_error")
