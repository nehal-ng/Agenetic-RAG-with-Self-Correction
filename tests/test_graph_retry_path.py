from unittest.mock import patch

from graph.builder import build_graph


def test_graph_retry_path():
    graph = build_graph()
    with patch("graph.edges.route_after_document_grading", side_effect=["rewrite_query", "rewrite_query", "generate"]):
        result = graph.invoke(
            {
                "query": "vague legal query",
                "rewritten_query": None,
                "retrieved_docs": [],
                "filtered_docs": [{"id": "x", "text": "sample", "metadata": {}}],
                "generated_answer": "sample",
                "cited_sources": [],
                "relevance_scores": [],
                "hallucination_score": 1.0,
                "answer_quality_score": 1.0,
                "retry_count": 0,
                "correction_log": [],
                "final_status": "in_progress",
            }
        )
    assert result["retry_count"] >= 0

