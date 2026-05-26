from graph.builder import build_graph


def test_graph_happy_path():
    graph = build_graph()
    result = graph.invoke(
        {
            "query": "What principle guides grant of bail in non-bailable offences?",
            "rewritten_query": None,
            "retrieved_docs": [],
            "filtered_docs": [],
            "generated_answer": None,
            "cited_sources": [],
            "relevance_scores": [],
            "hallucination_score": None,
            "answer_quality_score": None,
            "retry_count": 0,
            "correction_log": [],
            "final_status": "in_progress",
        }
    )
    assert result["generated_answer"]
    assert result["final_status"] == "success"


def test_graph_happy_path_for_fir_registration_query():
    graph = build_graph()
    result = graph.invoke(
        {
            "query": "Can police simply refuse to record a cognizable complaint at the desk?",
            "rewritten_query": None,
            "retrieved_docs": [],
            "filtered_docs": [],
            "generated_answer": None,
            "cited_sources": [],
            "relevance_scores": [],
            "hallucination_score": None,
            "answer_quality_score": None,
            "retry_count": 0,
            "correction_log": [],
            "final_status": "in_progress",
        }
    )
    assert result["generated_answer"]
    assert result["final_status"] == "success"
