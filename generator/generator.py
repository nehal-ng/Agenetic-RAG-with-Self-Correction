from __future__ import annotations

import re

from monitoring.tracing import traceable_function
from shared.embeddings import tokenize
from shared.legal_terms import concept_alignment_adjustment, detect_concepts, keywords_for_concepts
from shared.llm import heuristic_hallucination, prompt_text
from shared.models import Document, GeneratedAnswer


def _format_context(context: list[Document]) -> str:
    blocks = []
    for doc in context:
        source = doc.metadata.get("source", doc.id)
        blocks.append(f"[{source}] {doc.text}")
    return "\n\n".join(blocks)


def _split_sentences(text: str) -> list[str]:
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]


def _extractive_answer(query: str, context: list[Document]) -> str:
    if not context:
        return "The provided context does not contain enough information to answer this query."
    query_tokens = set(tokenize(query))
    query_concepts = detect_concepts(query)
    concept_keywords = keywords_for_concepts(query_concepts)
    scored_segments: list[tuple[int, float, str, str]] = []
    for doc in context:
        source = doc.metadata.get("source", doc.id)
        segments = _split_sentences(doc.text)
        for segment in segments:
            segment_tokens = set(tokenize(segment))
            overlap = len(query_tokens & segment_tokens)
            concept_overlap = len(concept_keywords & segment_tokens)
            alignment = concept_alignment_adjustment(query, segment)
            score = (overlap * 4) + (concept_overlap * 3) + int(alignment * 20)
            if query.lower() in segment.lower():
                score += 10
            scored_segments.append((score, alignment, segment, source))

    scored_segments.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[int, str, str]] = []
    top_score = scored_segments[0][0] if scored_segments else 0
    for item in scored_segments:
        score, alignment, segment, source = item
        if selected and score < max(1, int(top_score * 0.65)):
            continue
        if selected and alignment < 0:
            continue
        if any(segment == chosen_segment for _, chosen_segment, _ in selected):
            continue
        selected.append((score, segment, source))
        if len(selected) >= 2:
            break
    if not selected:
        selected = [(0, context[0].text, context[0].metadata.get("source", context[0].id))]
    parts = [f"{segment} [{source}]" for _, segment, source in selected]
    return " ".join(parts)


def _looks_like_prompt_leak(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in [
            "you are a precise legal assistant",
            "for every claim you make",
            "if the context does not contain enough information",
            "do not hallucinate",
            "answer:",
        ]
    )


def _select_grounded_answer(query: str, model_text: str, fallback_text: str, context: list[Document]) -> str:
    candidate = model_text.strip()
    if not candidate:
        return fallback_text
    support = heuristic_hallucination(query, [doc.text for doc in context], candidate)["score"]
    if _looks_like_prompt_leak(candidate):
        return fallback_text
    if support < 0.68:
        return fallback_text
    return candidate


@traceable_function(run_type="tool", name="generate_answer")
def generate_answer(query: str, context: list[Document]) -> GeneratedAnswer:
    formatted_context = _format_context(context)
    fallback_text = _extractive_answer(query, context)
    prompt = (
        "You are a precise legal assistant. Answer the query using ONLY the provided context.\n"
        "Prefer a direct 2-4 sentence answer over a long summary.\n"
        "For every claim you make, cite the source document by name.\n"
        "If the context does not contain enough information, say so explicitly.\n"
        "Do not hallucinate. Do not use prior knowledge.\n\n"
        f"Query: {query}\n\nContext:\n{formatted_context}\n\nAnswer:"
    )
    model_text = prompt_text(prompt, fallback_text).strip()
    text = _select_grounded_answer(query, model_text, fallback_text, context)
    all_sources = sorted({doc.metadata.get("source", doc.id) for doc in context})
    cited = [source for source in all_sources if source in text]
    sources = cited or all_sources
    token_count = len(re.findall(r"\w+", text))
    return GeneratedAnswer(text=text, cited_sources=sources, token_count=token_count)
