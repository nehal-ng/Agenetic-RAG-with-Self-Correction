from shared.llm import (
    active_llm_provider,
    get_llm_model_name,
    heuristic_answer_quality,
    heuristic_hallucination,
    heuristic_relevance,
    live_llm_enabled,
    prompt_json,
    prompt_text,
)


def test_llm_fallback_helpers():
    assert heuristic_relevance("article 21", "article 21 protects liberty")["score"] > 0
    assert prompt_text("task", "fallback") == "fallback"
    payload = prompt_json("task", {"score": 0.5, "reason": "fallback"})
    assert payload["score"] == 0.5
    assert heuristic_answer_quality("bail", "bail is guided by seriousness")["score"] > 0
    assert "score" in heuristic_hallucination("bail", ["bail seriousness"], "bail seriousness")


def test_ollama_provider_selection(monkeypatch):
    monkeypatch.setenv("AGENTIC_RAG_USE_HEURISTICS", "false")
    monkeypatch.setenv("AGENTIC_RAG_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert live_llm_enabled() is True
    assert active_llm_provider() == "ollama"
    assert get_llm_model_name() == "llama3.2:3b"
