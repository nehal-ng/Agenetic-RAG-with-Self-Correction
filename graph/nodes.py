from __future__ import annotations

from generator.generator import generate_answer
from graders.answer_quality_grader import grade_answer_quality
from graders.hallucination_grader import grade_hallucination
from graders.relevance_grader import grade_relevance
from graph.state import AgentState
from monitoring.tracing import traceable_function
from retrieval.retriever import hybrid_search
from rewriter.query_rewriter import rewrite_query
from shared.config import get_config
from shared.models import Document


def _to_documents(payload: list[dict]) -> list[Document]:
    return [Document(id=item["id"], text=item["text"], metadata=item["metadata"]) for item in payload]


@traceable_function(run_type="tool", name="node_retrieve")
def node_retrieve(state: AgentState) -> AgentState:
    query = state.get("rewritten_query") or state["query"]
    docs = hybrid_search(query=query, top_k=state.get("top_k"))
    state["retrieved_docs"] = [{"id": doc.id, "text": doc.text, "metadata": doc.metadata} for doc in docs]
    state["correction_log"].append(f"Retrieved {len(docs)} documents for query '{query}'.")
    return state


@traceable_function(run_type="tool", name="node_grade_documents")
def node_grade_documents(state: AgentState) -> AgentState:
    filtered = []
    scores = []
    scored_docs = []
    for item in state["retrieved_docs"]:
        result = grade_relevance(state.get("rewritten_query") or state["query"], item["text"])
        scores.append(result.score)
        scored_doc = {**item, "relevance_score": result.score}
        scored_docs.append(scored_doc)
        if result.passed:
            filtered.append(scored_doc)
        state["correction_log"].append(f"Document {item['id']} relevance={result.score:.2f} ({result.reason}).")
    candidate_docs = filtered
    if not candidate_docs:
        near_miss_docs = [item for item in scored_docs if item.get("relevance_score", 0.0) >= 0.25]
        candidate_docs = near_miss_docs[:2]
    candidate_docs.sort(key=lambda item: item.get("relevance_score", 0.0), reverse=True)
    state["filtered_docs"] = candidate_docs[:3]
    state["relevance_scores"] = scores
    return state


@traceable_function(run_type="tool", name="node_generate")
def node_generate(state: AgentState) -> AgentState:
    documents = _to_documents(state["filtered_docs"])
    answer = generate_answer(state.get("rewritten_query") or state["query"], documents)
    state["generated_answer"] = answer.text
    state["cited_sources"] = answer.cited_sources
    state["correction_log"].append(f"Generated answer with {len(answer.cited_sources)} cited sources.")
    return state


@traceable_function(run_type="tool", name="node_grade_hallucination")
def node_grade_hallucination(state: AgentState) -> AgentState:
    contexts = [item["text"] for item in state["filtered_docs"]]
    result = grade_hallucination(state.get("rewritten_query") or state["query"], contexts, state["generated_answer"] or "")
    state["hallucination_score"] = result.score
    state["correction_log"].append(f"Hallucination score={result.score:.2f}; unsupported_claims={result.unsupported_claims}.")
    return state


@traceable_function(run_type="tool", name="node_grade_answer_quality")
def node_grade_answer_quality(state: AgentState) -> AgentState:
    result = grade_answer_quality(state["query"], state["generated_answer"] or "")
    state["answer_quality_score"] = result.score
    state["correction_log"].append(f"Answer quality score={result.score:.2f} ({result.reason}).")
    return state


@traceable_function(run_type="tool", name="node_rewrite_query")
def node_rewrite_query(state: AgentState) -> AgentState:
    state["retry_count"] += 1
    failed_reason = state["correction_log"][-1] if state["correction_log"] else "insufficient_retrieval"
    state["rewritten_query"] = rewrite_query(state["query"], failed_reason, state["retry_count"])
    state["correction_log"].append(f"Rewrote query on retry {state['retry_count']}.")
    return state


@traceable_function(run_type="tool", name="node_low_confidence_response")
def node_low_confidence_response(state: AgentState) -> AgentState:
    state["generated_answer"] = get_config().agent.low_confidence_message
    state["final_status"] = "low_confidence"
    state["correction_log"].append("Returned low confidence response after retries.")
    return state


@traceable_function(run_type="tool", name="node_finalize")
def node_finalize(state: AgentState) -> AgentState:
    state["final_status"] = "success"
    state["correction_log"].append("Finalized successful response.")
    return state
