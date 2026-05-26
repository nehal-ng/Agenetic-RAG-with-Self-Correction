import os

import pytest

from ingestion.chunker import semantic_chunk
from ingestion.indexer import build_index
from ingestion.loader import load_inputs
from shared.config import ROOT_DIR


@pytest.fixture(scope="session", autouse=True)
def prepare_indexes():
    os.environ["AGENTIC_RAG_USE_HEURISTICS"] = "true"
    corpus_dir = ROOT_DIR / "data" / "corpus"
    paths = [str(path) for path in corpus_dir.glob("*.txt")]
    raw_documents = load_inputs(paths=paths)
    chunks = semantic_chunk(raw_documents)
    build_index(chunks, replace_existing=True)
    return chunks
