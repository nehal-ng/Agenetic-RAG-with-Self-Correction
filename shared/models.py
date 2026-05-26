from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GradeResult:
    score: float
    passed: bool
    reason: str = ""
    unsupported_claims: list[str] = field(default_factory=list)


@dataclass
class GeneratedAnswer:
    text: str
    cited_sources: list[str]
    token_count: int


def utc_now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

