from __future__ import annotations

import json
import os
import re
from typing import Any

import requests
from tenacity import retry, stop_after_attempt, wait_fixed

from monitoring.tracing import estimate_cost_usd, estimated_token_count, traceable_function
from shared.embeddings import tokenize
from shared.config import get_config
from shared.environment import load_environment
from shared.legal_terms import concept_alignment_adjustment, detect_concepts, keywords_for_concepts
from shared.logging_utils import get_logger

logger = get_logger(__name__)
load_environment()

def using_heuristics() -> bool:
    return os.getenv("AGENTIC_RAG_USE_HEURISTICS", "true").lower() == "true"


def active_llm_provider() -> str:
    explicit = os.getenv("AGENTIC_RAG_LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if os.getenv("OLLAMA_MODEL") or os.getenv("OLLAMA_BASE_URL"):
        return "ollama"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "ollama"


def live_llm_enabled() -> bool:
    if using_heuristics():
        return False
    provider = active_llm_provider()
    if provider == "openai":
        return bool(os.getenv("OPENAI_API_KEY"))
    return provider == "ollama"


def get_llm_model_name() -> str:
    if active_llm_provider() == "ollama":
        return os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
    return os.getenv("OPENAI_MODEL", get_config().llm.model)


def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def _keyword_overlap_score(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = set(tokenize(text))
    if not q:
        return 0.0
    overlap = len(q & t)
    coverage = overlap / len(q)
    bonus = min(0.25, overlap * 0.04)
    return min(1.0, coverage + bonus)


def _split_claims(text: str) -> list[str]:
    cleaned = re.sub(r"\[[^\]]+\]", "", text)
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", cleaned) if segment.strip()]


def _claim_support_score(claim: str, context_segments: list[str]) -> float:
    claim_tokens = set(tokenize(claim))
    if not claim_tokens:
        return 0.0
    best = 0.0
    claim_lower = claim.lower()
    for context in context_segments:
        context_tokens = set(tokenize(context))
        if not context_tokens:
            continue
        overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
        if claim_lower in context.lower():
            overlap = max(overlap, 0.95)
        best = max(best, min(1.0, overlap))
    return best


def _openai_prompt_text(task: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=get_llm_model_name(),
        temperature=0,
        messages=[{"role": "user", "content": task}],
    )
    return (response.choices[0].message.content or "").strip()


def _openai_prompt_json(task: str) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=get_llm_model_name(),
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": task}],
    )
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


def _extract_json_object(payload: str) -> dict[str, Any]:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        start = payload.find("{")
        end = payload.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(payload[start : end + 1])


def _ollama_generate(task: str, json_mode: bool = False) -> str:
    response = requests.post(
        f"{get_ollama_base_url()}/api/generate",
        json={
            "model": get_llm_model_name(),
            "prompt": task,
            "stream": False,
            "format": "json" if json_mode else "",
            "options": {"temperature": 0},
        },
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    return str(payload.get("response", "")).strip()


def invoke_text(task: str) -> str:
    provider = active_llm_provider()
    if provider == "ollama":
        return _ollama_generate(task, json_mode=False)
    if provider == "openai":
        return _openai_prompt_text(task)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def invoke_json(task: str) -> dict[str, Any]:
    provider = active_llm_provider()
    if provider == "ollama":
        return _extract_json_object(_ollama_generate(task, json_mode=True))
    if provider == "openai":
        return _openai_prompt_json(task)
    raise ValueError(f"Unsupported LLM provider: {provider}")


@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
@traceable_function(run_type="llm", name="prompt_json")
def prompt_json(task: str, fallback: dict[str, Any]) -> dict[str, Any]:
    if using_heuristics():
        return fallback
    if active_llm_provider() == "ollama" and os.getenv("AGENTIC_RAG_USE_MODEL_JSON", "false").lower() != "true":
        return fallback
    try:
        return invoke_json(task)
    except Exception as exc:
        logger.warning("Falling back to heuristic JSON response: %s", exc)
        return fallback


@traceable_function(run_type="llm", name="prompt_text")
def prompt_text(task: str, fallback: str) -> str:
    if using_heuristics():
        return fallback
    try:
        output = invoke_text(task) or fallback
        prompt_tokens = estimated_token_count(task)
        completion_tokens = estimated_token_count(output)
        provider = active_llm_provider()
        model = get_llm_model_name()
        estimated_cost = estimate_cost_usd(model, prompt_tokens, completion_tokens) if provider == "openai" else 0.0
        logger.info(
            "LLM prompt_text usage | provider=%s model=%s prompt_tokens=%s completion_tokens=%s estimated_cost_usd=%s",
            provider,
            model,
            prompt_tokens,
            completion_tokens,
            estimated_cost,
        )
        return output
    except Exception as exc:
        logger.warning("Falling back to heuristic text response: %s", exc)
        return fallback


def heuristic_relevance(query: str, document: str) -> dict[str, Any]:
    score = _keyword_overlap_score(query, document)
    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(document))
    concepts = detect_concepts(query)
    concept_keywords = keywords_for_concepts(concepts)
    expanded_matches = len(concept_keywords & document_tokens)
    concept_coverage = expanded_matches / max(1, len(concept_keywords))
    score = min(1.0, score + min(0.2, concept_coverage * 0.3) + concept_alignment_adjustment(query, document))
    return {"score": score, "reason": "keyword_overlap"}


def heuristic_hallucination(query: str, context: list[str], answer: str) -> dict[str, Any]:
    merged = " ".join(context)
    cleaned_answer = answer
    cleaned_answer = cleaned_answer.replace("Retrieved legal context states:", "")
    cleaned_answer = cleaned_answer.replace("The provided context does not contain enough information to answer this query.", "")
    cleaned_answer = re.sub(r"\[[^\]]+\]", "", cleaned_answer)
    cleaned_answer = " ".join(cleaned_answer.split())
    context_segments = [segment for text in context for segment in _split_claims(text)]
    claims = _split_claims(cleaned_answer)
    if claims and context_segments:
        claim_scores = [_claim_support_score(claim, context_segments) for claim in claims]
        score = sum(claim_scores) / len(claim_scores)
        answer_concepts = detect_concepts(cleaned_answer)
        if set(answer_concepts) & set(detect_concepts(query)):
            score = min(1.0, score + 0.08)
        unsupported = [claim for claim, claim_score in zip(claims, claim_scores) if claim_score < 0.4]
    else:
        score = _keyword_overlap_score(cleaned_answer, merged)
        unsupported = []
    if score < 0.8:
        if claims and context_segments:
            unsupported = [claim for claim in unsupported if claim]
        if not unsupported:
            unsupported.append("Some answer claims appear unsupported by the retrieved context.")
    return {"score": score, "unsupported_claims": unsupported}


def heuristic_answer_quality(query: str, answer: str) -> dict[str, Any]:
    score = _keyword_overlap_score(query, answer)
    query_tokens = set(tokenize(query))
    answer_tokens = set(tokenize(answer))
    concepts = detect_concepts(query)
    concept_keywords = keywords_for_concepts(concepts)
    expanded_matches = len(concept_keywords & answer_tokens)
    direct_reference_bonus = 0.08 if answer.strip().startswith("According to") or "[" in answer else 0.0
    score = min(1.0, score + expanded_matches * 0.05 + direct_reference_bonus + max(0.0, concept_alignment_adjustment(query, answer)))
    return {"score": score, "reason": "query_answer_overlap"}
