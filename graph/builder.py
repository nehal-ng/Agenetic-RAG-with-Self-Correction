from __future__ import annotations

from langgraph.graph import END, StateGraph

from graph.edges import (
    route_after_answer_quality_check,
    route_after_document_grading,
    route_after_hallucination_check,
)
from graph.nodes import (
    node_finalize,
    node_generate,
    node_grade_answer_quality,
    node_grade_documents,
    node_grade_hallucination,
    node_low_confidence_response,
    node_retrieve,
    node_rewrite_query,
)
from graph.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("grade_documents", node_grade_documents)
    graph.add_node("generate", node_generate)
    graph.add_node("grade_hallucination", node_grade_hallucination)
    graph.add_node("grade_answer_quality", node_grade_answer_quality)
    graph.add_node("rewrite_query", node_rewrite_query)
    graph.add_node("low_confidence", node_low_confidence_response)
    graph.add_node("finalize", node_finalize)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_document_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query", "low_confidence": "low_confidence"},
    )
    graph.add_edge("generate", "grade_hallucination")
    graph.add_conditional_edges(
        "grade_hallucination",
        route_after_hallucination_check,
        {"grade_answer_quality": "grade_answer_quality", "rewrite_query": "rewrite_query", "low_confidence": "low_confidence"},
    )
    graph.add_conditional_edges(
        "grade_answer_quality",
        route_after_answer_quality_check,
        {"finalize": "finalize", "rewrite_query": "rewrite_query", "low_confidence": "low_confidence"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("low_confidence", END)
    graph.add_edge("finalize", END)
    return graph.compile()

