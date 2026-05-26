from evaluation.run_eval import (
    _local_eval_for_result,
    _selected_eval_questions,
    _token_f1,
    _write_failure_analysis,
    build_eval_dataset_if_missing,
    render_eval_report,
    run_agentic,
    run_baseline,
)
from graph.edges import route_after_answer_quality_check, route_after_hallucination_check
from monitoring.tracing import traced_span
from shared.metrics import ensure_metrics, record_query_metrics, summarize_metrics


def test_edge_routes():
    base = {
        "query": "x",
        "rewritten_query": None,
        "retrieved_docs": [],
        "filtered_docs": [{"id": "1", "text": "doc", "metadata": {}}],
        "generated_answer": "answer",
        "cited_sources": [],
        "relevance_scores": [],
        "hallucination_score": 0.2,
        "answer_quality_score": 0.2,
        "top_k": 3,
        "retry_count": 0,
        "correction_log": [],
        "final_status": "in_progress",
    }
    assert route_after_hallucination_check(base) == "rewrite_query"
    base["hallucination_score"] = 1.0
    assert route_after_answer_quality_check(base) == "rewrite_query"
    base["answer_quality_score"] = 0.55
    base["cited_sources"] = ["article14_classification.txt"]
    assert route_after_answer_quality_check(base) == "finalize"


def test_token_f1_and_eval_selection_helpers():
    assert _token_f1("privacy dignity autonomy", "privacy autonomy dignity") == 1.0
    assert _selected_eval_questions([{"q": 1}, {"q": 2}, {"q": 3}])[:2]


def test_local_eval_metrics_and_failure_analysis(tmp_path):
    item = {
        "question": "What does privacy protect?",
        "ground_truth": "Privacy protects dignity and autonomy.",
        "reference_sources": ["article21_privacy.txt"],
    }
    baseline = {
        "answer": "Privacy protects dignity and autonomy. [article21_privacy.txt]",
        "sources": ["article21_privacy.txt"],
        "retrieved_sources": ["article21_privacy.txt"],
        "final_status": "success",
        "retry_count": 0,
    }
    agentic = {
        "generated_answer": "I could not find a reliable answer for this query after multiple attempts.",
        "cited_sources": ["article21_privacy.txt"],
        "retrieved_docs": [{"id": "1", "metadata": {"source": "article21_privacy.txt"}}],
        "filtered_docs": [],
        "final_status": "low_confidence",
        "retry_count": 3,
    }
    baseline_metrics = _local_eval_for_result(item, baseline, mode="baseline")
    agentic_metrics = _local_eval_for_result(item, agentic, mode="agentic")
    report_rows = [{"question": item["question"], "baseline": baseline_metrics, "agentic": agentic_metrics}]
    path = _write_failure_analysis(report_rows, tmp_path)
    contents = path.read_text(encoding="utf-8")
    assert "Agentic Wins" in contents
    assert "No successful agentic improvements were recorded." in contents
    assert "Regressions" in contents


def test_metrics_and_tracing():
    ensure_metrics()
    with traced_span("unit-test", {"case": "metrics"}):
        record_query_metrics(latency_ms=12.0, retry_count=1, status="success", hallucination_score=0.9, answer_quality_score=0.8)
    summary = summarize_metrics()
    assert summary["total_queries"] >= 1


def test_evaluation_report_builds():
    build_eval_dataset_if_missing()
    baseline = run_baseline("What does Article 21 protect?")
    agentic = run_agentic("What does Article 21 protect?")
    report = render_eval_report()
    assert baseline["answer"]
    assert agentic["generated_answer"]
    assert report.exists()
