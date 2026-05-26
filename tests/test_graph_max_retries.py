from graph.edges import route_after_document_grading


def test_graph_max_retries():
    route = route_after_document_grading(
        {
            "query": "unknown",
            "rewritten_query": None,
            "retrieved_docs": [],
            "filtered_docs": [],
            "generated_answer": None,
            "cited_sources": [],
            "relevance_scores": [],
            "hallucination_score": None,
            "answer_quality_score": None,
            "retry_count": 3,
            "correction_log": [],
            "final_status": "in_progress",
        }
    )
    assert route == "low_confidence"

