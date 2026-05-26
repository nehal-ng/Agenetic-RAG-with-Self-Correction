from rewriter.query_rewriter import rewrite_query


def test_query_rewriter_changes_query():
    original = "bail"
    rewritten = rewrite_query(original, "low relevance", 1)
    assert rewritten
    assert rewritten != original


def test_query_rewriter_uses_deterministic_local_fallback(monkeypatch):
    monkeypatch.setenv("AGENTIC_RAG_USE_HEURISTICS", "false")
    monkeypatch.setenv("AGENTIC_RAG_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("AGENTIC_RAG_USE_MODEL_REWRITES", "false")
    rewritten = rewrite_query("What protects privacy from surveillance?", "weak answer", 1)
    assert rewritten != "What protects privacy from surveillance?"
    assert "privacy" in rewritten.lower()
    assert "proportionality" in rewritten.lower()
