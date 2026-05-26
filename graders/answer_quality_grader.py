from __future__ import annotations

from monitoring.tracing import traceable_function
from shared.config import get_config
from shared.llm import heuristic_answer_quality, prompt_json
from shared.logging_utils import get_logger
from shared.models import GradeResult

logger = get_logger(__name__)


@traceable_function(run_type="tool", name="grade_answer_quality")
def grade_answer_quality(query: str, answer: str) -> GradeResult:
    config = get_config()
    prompt = (
        "Does this answer actually address the query? Score 0.0 to 1.0. Return JSON: "
        "{\"score\": float, \"reason\": str}\n\n"
        f"Query: {query}\n\nAnswer:\n{answer}"
    )
    try:
        payload = prompt_json(prompt, heuristic_answer_quality(query, answer))
        score = float(payload.get("score", 0.0))
        reason = str(payload.get("reason", "unknown"))
        return GradeResult(score=score, passed=score >= config.graders.answer_quality_threshold, reason=reason)
    except Exception as exc:
        logger.exception("Answer quality grader failed: %s", exc)
        return GradeResult(score=0.0, passed=False, reason="grader_error")
