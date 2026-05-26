from ingestion.chunker import semantic_chunk
from ingestion.indexer import build_index
from ingestion.loader import load_inputs
from shared.config import ROOT_DIR


def main() -> None:
    corpus_dir = ROOT_DIR / "data" / "corpus"
    paths = [str(path) for path in corpus_dir.glob("*.txt")]
    raw_documents = load_inputs(paths=paths)
    chunks = semantic_chunk(raw_documents)
    build_index(chunks, replace_existing=True)
    print(f"Indexed {len(chunks)} chunks from {len(paths)} source files.")


if __name__ == "__main__":
    main()
