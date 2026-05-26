from __future__ import annotations

import re

import numpy as np

from shared.config import get_config
from shared.embeddings import cosine_similarity, embed_texts
from shared.logging_utils import get_logger
from shared.models import Document

logger = get_logger(__name__)


def _split_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return sentences or [text]


def semantic_chunk(documents: list[Document]) -> list[Document]:
    config = get_config()
    threshold = config.embedding.semantic_similarity_threshold
    chunked: list[Document] = []
    for document in documents:
        sentences = _split_sentences(document.text)
        embeddings = [np.array(v) for v in embed_texts(sentences)]
        if not sentences:
            continue
        current = [sentences[0]]
        chunk_index = 1
        for idx in range(1, len(sentences)):
            similarity = cosine_similarity(embeddings[idx - 1], embeddings[idx])
            candidate = " ".join(current + [sentences[idx]])
            if similarity >= threshold and len(candidate) <= config.embedding.chunk_size * 6:
                current.append(sentences[idx])
            else:
                chunked.append(
                    Document(
                        id=f"{document.id}-chunk-{chunk_index}",
                        text=" ".join(current),
                        metadata={**document.metadata, "parent_document_id": document.id, "chunk_index": chunk_index},
                    )
                )
                current = [sentences[idx]]
                chunk_index += 1
        if current:
            chunked.append(
                Document(
                    id=f"{document.id}-chunk-{chunk_index}",
                    text=" ".join(current),
                    metadata={**document.metadata, "parent_document_id": document.id, "chunk_index": chunk_index},
                )
            )
    avg_chunk_size = sum(len(doc.text.split()) for doc in chunked) / max(len(chunked), 1)
    logger.info("Semantic chunking produced %s chunks with average size %.2f words", len(chunked), avg_chunk_size)
    return chunked

