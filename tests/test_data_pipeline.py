from ingestion.chunker import semantic_chunk
from ingestion.indexer import build_index, load_bm25
from ingestion.loader import load_inputs
from shared.config import ROOT_DIR


def test_loader_chunker_and_bm25_pipeline():
    sample = ROOT_DIR / "data" / "corpus" / "contract_interpretation.txt"
    docs = load_inputs(paths=[str(sample)])
    assert len(docs) == 1
    chunks = semantic_chunk(docs)
    assert len(chunks) >= 1
    build_index(chunks)
    bm25, stored_docs = load_bm25()
    assert bm25 is not None
    assert len(stored_docs) >= 1

