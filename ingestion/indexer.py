from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from shared.chroma import get_chroma_client
from shared.config import ROOT_DIR, get_config
from shared.embeddings import embed_texts, tokenize
from shared.logging_utils import get_logger
from shared.models import Document

logger = get_logger(__name__)


def _sanitize_metadata(metadata: dict) -> dict:
    clean = {}
    for key, value in metadata.items():
        if value is None:
            clean[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


def build_index(documents: list[Document], replace_existing: bool = False) -> None:
    config = get_config()
    chroma_dir = ROOT_DIR / config.paths.chroma_dir
    chroma_dir.mkdir(parents=True, exist_ok=True)
    bm25_dir = ROOT_DIR / config.paths.bm25_dir
    bm25_dir.mkdir(parents=True, exist_ok=True)

    client = get_chroma_client()
    if replace_existing:
        try:
            client.delete_collection(name="legal_chunks")
        except Exception:
            pass
    collection = client.get_or_create_collection(name="legal_chunks")
    existing_documents: dict[str, Document] = {}
    if not replace_existing:
        bm25_file = bm25_dir / "bm25.json"
        if bm25_file.exists():
            try:
                _, stored_docs = load_bm25()
                existing_documents = {doc.id: doc for doc in stored_docs}
            except Exception:
                existing_documents = {}

    merged_documents = {**existing_documents, **{doc.id: doc for doc in documents}}
    merged_list = list(merged_documents.values())

    if not replace_existing:
        try:
            collection.delete(where={})
        except Exception:
            pass

    texts = [doc.text for doc in merged_list]
    embeddings = embed_texts(texts)
    metadatas = [_sanitize_metadata({**doc.metadata, "chunk_id": doc.id}) for doc in merged_list]
    ids = [doc.id for doc in merged_list]
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    tokenized = [tokenize(doc.text) for doc in merged_list]
    bm25 = BM25Okapi(tokenized)
    payload = {
        "documents": [{"id": doc.id, "text": doc.text, "metadata": doc.metadata} for doc in merged_list],
        "tokenized_corpus": tokenized,
        "bm25_vocab_size": len({token for row in tokenized for token in row}),
    }
    (bm25_dir / "bm25.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Indexed %s new chunks; total persisted chunks=%s", len(documents), len(merged_list))


def load_bm25() -> tuple[BM25Okapi, list[Document]]:
    bm25_file = ROOT_DIR / get_config().paths.bm25_dir / "bm25.json"
    payload = json.loads(bm25_file.read_text(encoding="utf-8"))
    documents = [Document(id=item["id"], text=item["text"], metadata=item["metadata"]) for item in payload["documents"]]
    bm25 = BM25Okapi(payload["tokenized_corpus"])
    return bm25, documents
