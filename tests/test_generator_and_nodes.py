from generator.generator import generate_answer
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
from shared.models import Document


def _state():
    return {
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


def test_generator_returns_sources():
    answer = generate_answer(
        "What does Article 21 protect?",
        [Document(id="1", text="Article 21 protects life and personal liberty.", metadata={"source": "sample.txt"})],
    )
    assert "Article 21" in answer.text
    assert "sample.txt" in answer.cited_sources


def test_generator_uses_grounded_fallback_for_prompt_leak(monkeypatch):
    monkeypatch.setattr(
        "generator.generator.prompt_text",
        lambda prompt, fallback: "You are a precise legal assistant. Do not hallucinate. Answer:",
    )
    answer = generate_answer(
        "What principle guides grant of bail in non-bailable offences?",
        [
            Document(
                id="bail-1",
                text="In non-bailable offences, courts consider the seriousness of the accusation, possibility of tampering with evidence, risk of absconding, and the broader interests of justice.",
                metadata={"source": "article21_bail.txt"},
            ),
            Document(
                id="bail-2",
                text="Anticipatory bail is pre-arrest protection intended to safeguard personal liberty when arrest appears likely on accusation of a non-bailable offence.",
                metadata={"source": "anticipatory_bail.txt"},
            ),
        ],
    )
    assert "seriousness of the accusation" in answer.text
    assert "You are a precise legal assistant" not in answer.text


def test_node_sequence():
    state = node_retrieve(_state())
    assert state["retrieved_docs"]
    state = node_grade_documents(state)
    state = node_generate(state)
    assert state["generated_answer"]
    state = node_grade_hallucination(state)
    state = node_grade_answer_quality(state)
    assert state["hallucination_score"] is not None
    assert state["answer_quality_score"] is not None


def test_rewrite_low_confidence_and_finalize_nodes():
    state = _state()
    state["correction_log"] = ["forced retry"]
    state = node_rewrite_query(state)
    assert state["retry_count"] == 1
    assert state["rewritten_query"]
    low = node_low_confidence_response(state)
    assert low["final_status"] == "low_confidence"
    done = node_finalize(low)
    assert done["final_status"] == "success"


def test_grade_documents_keeps_best_near_miss(monkeypatch):
    from shared.models import GradeResult

    def fake_grade_relevance(query: str, document: str) -> GradeResult:
        if "mandatory registration" in document:
            return GradeResult(score=0.28, passed=False, reason="near_miss")
        return GradeResult(score=0.12, passed=False, reason="weak")

    monkeypatch.setattr("graph.nodes.grade_relevance", fake_grade_relevance)
    state = _state()
    state["retrieved_docs"] = [
        {"id": "fir-1", "text": "FIR mandatory registration for cognizable offences.", "metadata": {"source": "criminal_procedure_fir.txt"}},
        {"id": "other-1", "text": "Unrelated text.", "metadata": {"source": "misc.txt"}},
    ]
    updated = node_grade_documents(state)
    assert updated["filtered_docs"]
    assert updated["filtered_docs"][0]["id"] == "fir-1"
