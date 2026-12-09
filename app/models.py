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
    document_score: float = 0.0
    database_score: float = 0.0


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

