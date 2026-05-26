from __future__ import annotations

import json
import os
import sys
import types
from collections import defaultdict
from pathlib import Path

from datasets import Dataset

from generator.generator import generate_answer
from graph.builder import build_graph
from graph.runtime import execute_graph
from retrieval.retriever import hybrid_search
from shared.config import ROOT_DIR, get_config
from shared.embeddings import LocalEmbeddingAdapter
from shared.embeddings import tokenize
from shared.llm import active_llm_provider, get_llm_model_name, get_ollama_base_url, invoke_text, live_llm_enabled

DEFAULT_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
LOCAL_BENCHMARK_NAME = "local_curated_benchmark"


def _ensure_ragas_compatibility() -> None:
    if "langchain_community.chat_models.vertexai" in sys.modules:
        return
    shim = types.ModuleType("langchain_community.chat_models.vertexai")
    shim.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules["langchain_community.chat_models.vertexai"] = shim


def _ragas_dependencies_ready() -> bool:
    return live_llm_enabled()


def _preflight_live_provider_access() -> None:
    invoke_text("Reply with exactly OK.")


def _selected_eval_questions(questions: list[dict]) -> list[dict]:
    configured = os.getenv("EVAL_SAMPLE_SIZE", "").strip()
    if configured:
        try:
            sample_size = max(1, min(len(questions), int(configured)))
        except ValueError:
            sample_size = len(questions)
    elif active_llm_provider() == "ollama":
        sample_size = min(len(questions), 12)
    else:
        sample_size = len(questions)
    return questions[:sample_size]


def _build_question_bank() -> list[dict]:
    corpus_dir = ROOT_DIR / "data" / "corpus"
    chunks = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        chunks.append({"source": str(path), "text": text, "title": path.stem.replace("_", " ")})

    templates = [
        "What legal principle is stated in this document?",
        "Summarize the rule discussed here.",
        "What does this source say about the issue it addresses?",
        "State the main holding or proposition from this source.",
        "What guidance does this source provide?",
    ]

    dataset = []
    counter = 0
    while len(dataset) < 50 and chunks:
        chunk = chunks[counter % len(chunks)]
        template = templates[counter % len(templates)]
        dataset.append(
            {
                "question": f"{template} Source focus: {chunk['title']}.",
                "ground_truth": chunk["text"],
                "reference_contexts": [chunk["text"]],
                "source": chunk["source"],
            }
        )
        counter += 1
    return dataset


def build_eval_dataset_if_missing() -> None:
    dataset_path = ROOT_DIR / get_config().paths.eval_dataset
    curated_path = ROOT_DIR / "evaluation" / "benchmarks" / "curated_legal_qa.json"
    if curated_path.exists():
        dataset = json.loads(curated_path.read_text(encoding="utf-8"))
    else:
        dataset = _build_question_bank()
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")


def run_baseline(question: str) -> dict:
    docs = hybrid_search(question)
    answer = generate_answer(question, docs)
    return {
        "answer": answer.text,
        "sources": answer.cited_sources,
        "retrieved_sources": [doc.metadata.get("source", doc.id) for doc in docs],
        "retrieved_contexts": [doc.text for doc in docs],
        "final_status": "success",
        "retry_count": 0,
    }


def run_agentic(question: str) -> dict:
    graph = build_graph()
    result, node_trace, _ = execute_graph(
        graph,
        {
            "query": question,
            "top_k": get_config().retrieval.top_k,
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
        },
    )
    result["node_trace"] = node_trace
    return result


def _load_ragas():
    _ensure_ragas_compatibility()
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    from ragas.run_config import RunConfig
    
    provider = active_llm_provider()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        chat_model = ChatOllama(
            model=get_llm_model_name(),
            base_url=get_ollama_base_url(),
            temperature=0,
            num_predict=192,
            keep_alive="10m",
        )
    else:
        from langchain_openai import ChatOpenAI

        chat_model = ChatOpenAI(model=get_llm_model_name(), temperature=0, max_retries=0)

    llm = LangchainLLMWrapper(chat_model)
    embeddings = LangchainEmbeddingsWrapper(LocalEmbeddingAdapter())
    run_config = RunConfig(
        timeout=int(os.getenv("EVAL_RAGAS_TIMEOUT", "300")),
        max_retries=int(os.getenv("EVAL_RAGAS_MAX_RETRIES", "1")),
        max_workers=int(os.getenv("EVAL_RAGAS_MAX_WORKERS", "1")),
    )
    metric_map = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    return evaluate, llm, embeddings, metric_map, run_config


def _build_eval_rows(mode: str, questions: list[dict]) -> list[dict]:
    rows = []
    for item in questions:
        if mode == "baseline":
            result = run_baseline(item["question"])
            rows.append(
                {
                    "question": item["question"],
                    "answer": result["answer"],
                    "retrieved_contexts": result["retrieved_contexts"],
                    "reference": item["ground_truth"],
                    "reference_contexts": item["reference_contexts"],
                }
            )
        else:
            result = run_agentic(item["question"])
            rows.append(
                {
                    "question": item["question"],
                    "answer": result["generated_answer"] or "",
                    "retrieved_contexts": [doc["text"] for doc in result["filtered_docs"] or result["retrieved_docs"]],
                    "reference": item["ground_truth"],
                    "reference_contexts": item["reference_contexts"],
                }
            )
    return rows


def _aggregate_scores(result) -> dict[str, float]:
    repr_dict = getattr(result, "_repr_dict", {})
    return {key: round(float(value), 4) for key, value in repr_dict.items()}


def _canonical_source_name(source: str) -> str:
    return Path(source).name


def _token_f1(left: str, right: str) -> float:
    left_tokens = tokenize(left)
    right_tokens = tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0
    left_counts = defaultdict(int)
    right_counts = defaultdict(int)
    for token in left_tokens:
        left_counts[token] += 1
    for token in right_tokens:
        right_counts[token] += 1
    overlap = sum(min(left_counts[token], right_counts[token]) for token in set(left_counts) & set(right_counts))
    if overlap == 0:
        return 0.0
    precision = overlap / len(left_tokens)
    recall = overlap / len(right_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def _safe_div(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _local_eval_for_result(item: dict, result: dict, mode: str) -> dict[str, float | str | list[str]]:
    answer = result["answer"] if mode == "baseline" else result["generated_answer"] or ""
    cited_sources = result["sources"] if mode == "baseline" else result["cited_sources"]
    retrieved_sources = result["retrieved_sources"] if mode == "baseline" else [
        doc["metadata"].get("source", doc["id"]) for doc in (result["filtered_docs"] or result["retrieved_docs"])
    ]
    normalized_cited = [_canonical_source_name(source) for source in cited_sources]
    normalized_retrieved = [_canonical_source_name(source) for source in retrieved_sources]
    reference_sources = [_canonical_source_name(source) for source in item.get("reference_sources", [])]
    source_hits = len(set(normalized_cited) & set(reference_sources))
    retrieval_hits = len(set(normalized_retrieved) & set(reference_sources))
    low_confidence = 1.0 if result.get("final_status") == "low_confidence" else 0.0
    answer_overlap = _token_f1(answer, item["ground_truth"])
    citation_precision = _safe_div(source_hits, len(set(normalized_cited)))
    citation_recall = _safe_div(source_hits, len(set(reference_sources)))
    retrieval_recall = _safe_div(retrieval_hits, len(set(reference_sources)))
    composite = round((answer_overlap * 0.45) + (citation_precision * 0.2) + (citation_recall * 0.15) + (retrieval_recall * 0.15) + ((1 - low_confidence) * 0.05), 4)
    return {
        "question": item["question"],
        "answer": answer,
        "reference": item["ground_truth"],
        "cited_sources": normalized_cited,
        "reference_sources": reference_sources,
        "answer_overlap_f1": answer_overlap,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "retrieval_recall": retrieval_recall,
        "low_confidence": low_confidence,
        "composite": composite,
        "retry_count": float(result.get("retry_count", 0)),
        "final_status": result.get("final_status", "success"),
    }


def _summarize_local_metrics(rows: list[dict[str, float | str | list[str]]]) -> dict[str, float]:
    if not rows:
        return {
            "answer_overlap_f1": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "retrieval_recall": 0.0,
            "low_confidence_rate": 1.0,
            "avg_retries": 0.0,
            "composite": 0.0,
        }
    count = len(rows)
    return {
        "answer_overlap_f1": round(sum(float(row["answer_overlap_f1"]) for row in rows) / count, 4),
        "citation_precision": round(sum(float(row["citation_precision"]) for row in rows) / count, 4),
        "citation_recall": round(sum(float(row["citation_recall"]) for row in rows) / count, 4),
        "retrieval_recall": round(sum(float(row["retrieval_recall"]) for row in rows) / count, 4),
        "low_confidence_rate": round(sum(float(row["low_confidence"]) for row in rows) / count, 4),
        "avg_retries": round(sum(float(row["retry_count"]) for row in rows) / count, 2),
        "composite": round(sum(float(row["composite"]) for row in rows) / count, 4),
    }


def _truncate(text: str, limit: int = 220) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _source_list(row: dict) -> str:
    sources = row.get("cited_sources", [])
    return ", ".join(sources) if sources else "none"


def _first_difference(left: str, right: str) -> str:
    left_sentences = [sentence.strip() for sentence in left.split(".") if sentence.strip()]
    right_sentences = [sentence.strip() for sentence in right.split(".") if sentence.strip()]
    for sentence in right_sentences:
        if sentence and sentence not in left_sentences:
            return sentence
    return right_sentences[0] if right_sentences else _truncate(right)


def _render_example_block(title: str, delta: float, row: dict, include_status: bool = False) -> list[str]:
    baseline = row["baseline"]
    agentic = row["agentic"]
    lines = [
        f"### {title}",
        f"- Category: `{row.get('category', 'unknown')}` | Difficulty: `{row.get('difficulty', 'unknown')}` | Composite delta: `{delta:+.4f}`",
        f"- Ground truth: `{_truncate(str(agentic['reference']))}`",
        f"- Baseline answer: `{_truncate(str(baseline['answer']))}`",
        f"- Agentic answer: `{_truncate(str(agentic['answer']))}`",
        f"- Baseline cited sources: `{_source_list(baseline)}`",
        f"- Agentic cited sources: `{_source_list(agentic)}`",
        f"- Why this changed: `{_truncate(_first_difference(str(baseline['answer']), str(agentic['answer'])), 180)}`",
    ]
    if include_status:
        lines.append(f"- Agentic status: `{agentic['final_status']}`")
    lines.append("")
    return lines


def _write_failure_analysis(report_rows: list[dict[str, dict]], report_dir: Path) -> Path:
    analysis_path = report_dir / "failure_analysis.md"
    ranked = []
    for row in report_rows:
        baseline = row["baseline"]
        agentic = row["agentic"]
        delta = round(float(agentic["composite"]) - float(baseline["composite"]), 4)
        ranked.append((delta, row))
    ranked.sort(key=lambda item: item[0], reverse=True)
    wins = [
        (delta, row)
        for delta, row in ranked
        if delta > 0 and row["agentic"]["final_status"] == "success" and row["agentic"]["answer_overlap_f1"] >= row["baseline"]["answer_overlap_f1"]
    ][:3]
    regressions = [
        (delta, row)
        for delta, row in reversed(ranked)
        if delta < 0
    ][:3]
    remaining_failures = [
        (delta, row)
        for delta, row in sorted(ranked, key=lambda item: (item[1]["agentic"]["final_status"] == "success", item[0]))
        if row["agentic"]["final_status"] != "success"
    ][:3]
    category_counts = defaultdict(int)
    for _, row in ranked:
        category_counts[row.get("category", "unknown")] += 1

    lines = ["# Failure Analysis", "", "This file compares baseline and agentic outputs on the curated benchmark.", ""]
    lines.append("## Coverage")
    lines.append(f"- Questions analyzed: `{len(report_rows)}`")
    lines.append(f"- Categories covered: `{len(category_counts)}`")
    lines.append(f"- Distribution: `{', '.join(f'{category}={count}' for category, count in sorted(category_counts.items()))}`")
    lines.append("")
    lines.append("## Agentic Wins")
    if wins:
        for delta, row in wins:
            lines.extend(_render_example_block(row["question"], delta, row))
    else:
        lines.extend(["No successful agentic improvements were recorded.", ""])

    lines.append("## Remaining Failures")
    if remaining_failures:
        for delta, row in remaining_failures:
            lines.extend(_render_example_block(row["question"], delta, row, include_status=True))
    else:
        lines.extend(["No low-confidence agentic failures were recorded.", ""])

    lines.append("## Regressions")
    if regressions:
        for delta, row in regressions:
            lines.extend(_render_example_block(row["question"], delta, row, include_status=True))
    else:
        lines.extend(["No regressions were recorded.", ""])

    analysis_path.write_text("\n".join(lines), encoding="utf-8")
    return analysis_path


def _render_local_benchmark_report(questions: list[dict], report_path: Path) -> Path:
    detailed_rows = []
    baseline_rows = []
    agentic_rows = []
    for item in questions:
        baseline_result = run_baseline(item["question"])
        agentic_result = run_agentic(item["question"])
        baseline_metrics = _local_eval_for_result(item, baseline_result, mode="baseline")
        agentic_metrics = _local_eval_for_result(item, agentic_result, mode="agentic")
        baseline_metrics["category"] = item.get("category", "unknown")
        baseline_metrics["difficulty"] = item.get("difficulty", "unknown")
        agentic_metrics["category"] = item.get("category", "unknown")
        agentic_metrics["difficulty"] = item.get("difficulty", "unknown")
        baseline_rows.append(baseline_metrics)
        agentic_rows.append(agentic_metrics)
        detailed_rows.append(
            {
                "question": item["question"],
                "category": item.get("category", "unknown"),
                "difficulty": item.get("difficulty", "unknown"),
                "baseline": baseline_metrics,
                "agentic": agentic_metrics,
            }
        )

    baseline_summary = _summarize_local_metrics(baseline_rows)
    agentic_summary = _summarize_local_metrics(agentic_rows)
    deltas = {key: round(agentic_summary[key] - baseline_summary[key], 4) for key in baseline_summary}
    grouped: dict[str, dict[str, list[dict[str, float | str | list[str]]]]] = defaultdict(lambda: {"baseline": [], "agentic": []})
    for row in detailed_rows:
        grouped[row["category"]]["baseline"].append(row["baseline"])
        grouped[row["category"]]["agentic"].append(row["agentic"])
    category_rows = []
    for category, payload in sorted(grouped.items()):
        baseline_category = _summarize_local_metrics(payload["baseline"])
        agentic_category = _summarize_local_metrics(payload["agentic"])
        category_rows.append(
            f"| {category} | {len(payload['baseline'])} | {baseline_category['composite']:.4f} | {agentic_category['composite']:.4f} | {agentic_category['composite'] - baseline_category['composite']:+.4f} |"
        )

    report = f"""# Evaluation Report

Status: completed

Provider: `{active_llm_provider()}`
Evaluation mode: `{LOCAL_BENCHMARK_NAME}`
Questions evaluated: `{len(questions)}`

| System | Answer Overlap F1 | Citation Precision | Citation Recall | Retrieval Recall | Low Confidence Rate | Avg Retries | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline RAG | {baseline_summary['answer_overlap_f1']:.4f} | {baseline_summary['citation_precision']:.4f} | {baseline_summary['citation_recall']:.4f} | {baseline_summary['retrieval_recall']:.4f} | {baseline_summary['low_confidence_rate']:.4f} | {baseline_summary['avg_retries']:.2f} | {baseline_summary['composite']:.4f} |
| Agentic RAG | {agentic_summary['answer_overlap_f1']:.4f} | {agentic_summary['citation_precision']:.4f} | {agentic_summary['citation_recall']:.4f} | {agentic_summary['retrieval_recall']:.4f} | {agentic_summary['low_confidence_rate']:.4f} | {agentic_summary['avg_retries']:.2f} | {agentic_summary['composite']:.4f} |
| Delta | {deltas['answer_overlap_f1']:+.4f} | {deltas['citation_precision']:+.4f} | {deltas['citation_recall']:+.4f} | {deltas['retrieval_recall']:+.4f} | {deltas['low_confidence_rate']:+.4f} | {deltas['avg_retries']:+.2f} | {deltas['composite']:+.4f} |

## Category Breakdown

| Category | Questions | Baseline Composite | Agentic Composite | Delta |
|---|---:|---:|---:|---:|
{chr(10).join(category_rows)}
"""
    report_path.write_text(report, encoding="utf-8")
    (report_path.parent / "eval_details.json").write_text(json.dumps(detailed_rows, indent=2), encoding="utf-8")
    _write_failure_analysis(detailed_rows, report_path.parent)
    return report_path


def render_eval_report() -> Path:
    build_eval_dataset_if_missing()
    report_path = ROOT_DIR / "evaluation" / "results" / "eval_report.md"
    dataset_path = ROOT_DIR / get_config().paths.eval_dataset
    questions = _selected_eval_questions(json.loads(dataset_path.read_text(encoding="utf-8")))

    if not _ragas_dependencies_ready():
        report = """# Evaluation Report

Status: skipped

Reason: a live RAGAS run requires `AGENTIC_RAG_USE_HEURISTICS=false` and a configured live provider such as OpenAI or Ollama.
The evaluation pipeline is implemented, but it was not executed in this environment.
"""
        report_path.write_text(report, encoding="utf-8")
        return report_path

    if active_llm_provider() == "ollama" and os.getenv("EVAL_USE_RAGAS", "false").lower() != "true":
        return _render_local_benchmark_report(questions, report_path)

    try:
        _preflight_live_provider_access()
        evaluate, llm, embeddings, metric_map, run_config = _load_ragas()
        selected_metrics = [metric_map[name] for name in DEFAULT_METRICS]

        baseline_rows = _build_eval_rows("baseline", questions)
        agentic_rows = _build_eval_rows("agentic", questions)

        baseline_result = evaluate(
            Dataset.from_list(baseline_rows),
            metrics=selected_metrics,
            llm=llm,
            embeddings=embeddings,
            show_progress=False,
            run_config=run_config,
            batch_size=1,
        )
        agentic_result = evaluate(
            Dataset.from_list(agentic_rows),
            metrics=selected_metrics,
            llm=llm,
            embeddings=embeddings,
            show_progress=False,
            run_config=run_config,
            batch_size=1,
        )

        baseline_scores = _aggregate_scores(baseline_result)
        agentic_scores = _aggregate_scores(agentic_result)
        deltas = {name: round(agentic_scores.get(name, 0.0) - baseline_scores.get(name, 0.0), 4) for name in DEFAULT_METRICS}
    except Exception as exc:
        report = f"""# Evaluation Report

Status: failed

Reason: the live RAGAS run started, but the provider request failed.
Provider: `{active_llm_provider()}`
Error: `{type(exc).__name__}: {exc}`
"""
        report_path.write_text(report, encoding="utf-8")
        return report_path

    report = f"""# Evaluation Report

Status: completed

Provider: `{active_llm_provider()}`
Questions evaluated: `{len(questions)}`

| System | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|
| Baseline RAG | {baseline_scores.get('faithfulness', 0.0):.4f} | {baseline_scores.get('answer_relevancy', 0.0):.4f} | {baseline_scores.get('context_precision', 0.0):.4f} | {baseline_scores.get('context_recall', 0.0):.4f} |
| Agentic RAG | {agentic_scores.get('faithfulness', 0.0):.4f} | {agentic_scores.get('answer_relevancy', 0.0):.4f} | {agentic_scores.get('context_precision', 0.0):.4f} | {agentic_scores.get('context_recall', 0.0):.4f} |
| Delta | {deltas.get('faithfulness', 0.0):+.4f} | {deltas.get('answer_relevancy', 0.0):+.4f} | {deltas.get('context_precision', 0.0):+.4f} | {deltas.get('context_recall', 0.0):+.4f} |
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path
