from __future__ import annotations

from collections import defaultdict

from ingestion.indexer import load_bm25
from monitoring.tracing import traceable_function
from shared.chroma import get_chroma_client
from shared.config import ROOT_DIR, get_config
from shared.embeddings import embed_text, tokenize
from shared.logging_utils import get_logger
from shared.models import Document

logger = get_logger(__name__)


def _rrf(rank: int, rrf_k: int) -> float:
    return 1.0 / (rrf_k + rank)


@traceable_function(run_type="retriever", name="hybrid_search")
def hybrid_search(query: str, top_k: int | None = None) -> list[Document]:
    config = get_config()
    top_k = top_k or config.retrieval.top_k
    client = get_chroma_client()
    collection = client.get_or_create_collection(name="legal_chunks")

    dense_raw = collection.query(query_embeddings=[embed_text(query)], n_results=top_k)
    dense_docs: list[Document] = []
    for idx, doc_id in enumerate(dense_raw.get("ids", [[]])[0]):
        dense_docs.append(
            Document(
                id=doc_id,
                text=dense_raw["documents"][0][idx],
                metadata=dense_raw["metadatas"][0][idx],
            )
        )

    bm25, sparse_corpus = load_bm25()
    sparse_scores = bm25.get_scores(tokenize(query))
    sparse_ranked = sorted(enumerate(sparse_scores), key=lambda item: item[1], reverse=True)[:top_k]
    sparse_docs = [sparse_corpus[idx] for idx, _ in sparse_ranked]

    merged_scores: dict[str, float] = defaultdict(float)
    merged_docs: dict[str, Document] = {}
    for rank, doc in enumerate(dense_docs, start=1):
        merged_scores[doc.id] += _rrf(rank, config.retrieval.rrf_k) * config.retrieval.hybrid_alpha
        merged_docs[doc.id] = doc
    for rank, doc in enumerate(sparse_docs, start=1):
        merged_scores[doc.id] += _rrf(rank, config.retrieval.rrf_k) * (1 - config.retrieval.hybrid_alpha)
        merged_docs[doc.id] = doc

    ranked = sorted(merged_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    results = [merged_docs[doc_id] for doc_id, _ in ranked]
    logger.info("Hybrid retrieval returned %s documents for query '%s'", len(results), query)
    return results
