from __future__ import annotations

import os

import chromadb

from shared.config import ROOT_DIR, get_config
from shared.environment import load_environment

load_environment()


def get_chroma_client():
    host = os.getenv("CHROMA_HOST")
    port = os.getenv("CHROMA_PORT")
    if host:
        return chromadb.HttpClient(host=host, port=int(port or "8000"))
    return chromadb.PersistentClient(path=str(ROOT_DIR / get_config().paths.chroma_dir))
