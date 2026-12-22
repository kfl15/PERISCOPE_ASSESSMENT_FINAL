from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


@dataclass(frozen=True)
class LoadedSection:
    text: str
    source_name: str
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Build the section citation shown to the user."""
        return f"{self.source_name}#{self.location}" if self.location else self.source_name


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source_name: str
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Build the chunk citation shown to the user."""
        return f"{self.source_name}#{self.location}" if self.location else self.source_name


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    vector_score: float
    lexical_score: float


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    reason: str
    confidence: float = 0.0
    winning_margin: float = 0.0
    strategy: str = "full_agent"
    primary_tool: str | None = None
    allowed_tools: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    document_score: float = 0.0
    database_score: float = 0.0
    loan_score: float = 0.0
    matched_signals: dict[str, tuple[str, ...]] = field(default_factory=dict)
    application_id: int | None = None
    interpreted_question: str | None = None
    interpretation_summary: str | None = None
    preserved_terms: tuple[str, ...] = ()
    resolver_confidence: float | None = None
    resolver_used: bool = False
    resolver_accepted: bool = False
    fallback_route: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="The user's question")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Trim the question and reject whitespace-only input."""
        value = value.strip()
        if not value:
            raise ValueError("Provide a non-empty 'question'.")
        return value


class AskResponse(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    status: Literal["answered", "not_found"]


@dataclass
class RoutingEvidence:
    """Local to a single ask. Avoid serializing embeddings or passages in traces."""

    query: str
    top_k: int
    vector: list[float] | None = None
    hits: list[SearchHit] | None = None
    similarities: dict[str, float] = field(default_factory=dict)
    schema_match: str | None = None
    schema_similarity: float = 0.0
    passage_similarity: float = 0.0
    error: str | None = None
