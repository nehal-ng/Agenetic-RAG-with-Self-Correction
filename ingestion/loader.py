from __future__ import annotations

from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import fitz
import requests
from bs4 import BeautifulSoup

from shared.logging_utils import get_logger
from shared.models import Document, utc_now_iso

logger = get_logger(__name__)


def _build_metadata(source: str, page_number: int | None, domain: str) -> dict:
    return {
        "source": source,
        "page_number": page_number,
        "domain": domain,
        "ingestion_timestamp": utc_now_iso(),
    }


def load_pdf(path: Path, domain: str = "indian_legal") -> list[Document]:
    documents: list[Document] = []
    pdf = fitz.open(path)
    for page_index, page in enumerate(pdf):
        text = page.get_text("text").strip()
        if text:
            documents.append(
                Document(
                    id=f"{path.stem}-page-{page_index + 1}",
                    text=text,
                    metadata=_build_metadata(str(path), page_index + 1, domain),
                )
            )
    logger.info("Loaded %s PDF pages from %s", len(documents), path)
    return documents


def load_txt(path: Path, domain: str = "indian_legal") -> list[Document]:
    return [
        Document(
            id=path.stem,
            text=path.read_text(encoding="utf-8"),
            metadata=_build_metadata(str(path), None, domain),
        )
    ]


def load_url(url: str, domain: str = "indian_legal") -> list[Document]:
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    text = " ".join(s.strip() for s in soup.stripped_strings)
    host = urlparse(url).netloc
    return [Document(id=host, text=text, metadata=_build_metadata(url, None, domain))]


def load_inputs(paths: Iterable[str] | None = None, url: str | None = None, domain: str = "indian_legal") -> list[Document]:
    documents: list[Document] = []
    for item in paths or []:
        path = Path(item)
        if path.suffix.lower() == ".pdf":
            documents.extend(load_pdf(path, domain=domain))
        elif path.suffix.lower() == ".txt":
            documents.extend(load_txt(path, domain=domain))
    if url:
        documents.extend(load_url(url, domain=domain))
    return documents

