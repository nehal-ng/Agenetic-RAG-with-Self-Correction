from __future__ import annotations

from monitoring.tracing import traceable_function
from shared.config import get_config
from shared.llm import heuristic_hallucination, prompt_json
from shared.logging_utils import get_logger
from shared.models import GradeResult

logger = get_logger(__name__)


@traceable_function(run_type="tool", name="grade_hallucination")
def grade_hallucination(query: str, context: list[str], answer: str) -> GradeResult:
    config = get_config()
    prompt = (
        "Given this query, the retrieved context, and the generated answer, score how grounded the answer is in the context on a scale of 0.0 to 1.0. "
        "An answer that makes claims not supported by the context scores low. Return only JSON: "
        "{\"score\": float, \"unsupported_claims\": [str]}\n\n"
        f"Query: {query}\n\nContext:\n{context}\n\nAnswer:\n{answer}"
    )
    try:
        payload = prompt_json(prompt, heuristic_hallucination(query, context, answer))
        score = float(payload.get("score", 0.0))
        unsupported = [str(item) for item in payload.get("unsupported_claims", [])]
        return GradeResult(
            score=score,
            passed=score >= config.graders.hallucination_threshold,
            reason="groundedness_check",
            unsupported_claims=unsupported,
        )
    except Exception as exc:
        logger.exception("Hallucination grader failed: %s", exc)
        return GradeResult(score=0.0, passed=False, reason="grader_error", unsupported_claims=["grader_error"])
