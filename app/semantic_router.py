"""Shared reference embeddings and request-scoped semantic evidence."""
from __future__ import annotations

import numpy as np

from app.intent_examples import INTENT_EXAMPLES
from app.models import RoutingEvidence
from app.schema_index import schema_examples
from app.source_registry import SourceRegistry
from app.vector_store import ChromaHybridIndex, EmbedMany


def _normalized(vectors: list[list[float]], count: int) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != count or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding batch")
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(lengths > 0):
        raise ValueError("Empty embedding")
    return matrix / lengths


BANGLA_SEARCH_TERMS = {
    "ব্যক্তিগত ঋণ": "personal loan",
    "এসএমই ঋণ": "SME loan",
    "সর্বনিম্ন": "minimum",
    "মাসিক আয়": "monthly income",
}


class SemanticRouter:
    """One instance per service, used under the service lock."""

    def __init__(self, index: ChromaHybridIndex, embed: EmbedMany, model: str,
                 *, strict: bool = False, batch_size: int = 32):
        if batch_size <= 0:
            raise ValueError("Expected a positive batch size")
        self.index = index
        self.embed = embed
        self.model = model
        self.strict = strict
        self.batch_size = batch_size
        self._key = None
        self._references = np.empty((0, 0))
        self.last_error: str | None = None
        self.last_status = "untested"

    def collect(self, question: str, registry: SourceRegistry, top_k: int) -> RoutingEvidence:
        evidence = RoutingEvidence(question, top_k)
        self.last_error = None
        try:
            if registry.documents and not self.index.size:
                raise RuntimeError("Document index is empty")
            self._match(evidence, registry)
            if self.index.size:
                if self.strict and (self.index.collection.metadata or {}).get("embedding_model") != self.model:
                    raise ValueError("Unverified document embedding model")
                aliases = [term for key, term in BANGLA_SEARCH_TERMS.items() if key in question]
                evidence.hits = self.index.search(
                    " ".join([question, *aliases]), self.embed, top_k, query_vector=evidence.vector
                )
                if not self.index.dense_available or self.index.last_dense_error:
                    raise RuntimeError("Dense retrieval unavailable")
                evidence.passage_similarity = max(
                    (h.vector_score for h in evidence.hits), default=0.0
                )
            self.last_status = "hybrid" if self.index.size else "intent_only"
        except Exception as exc:
            self.last_status = "degraded"
            evidence.error = self.last_error = type(exc).__name__
            if self.strict:
                raise RuntimeError("Required semantic routing evidence unavailable") from exc
        return evidence

    def _match(self, evidence: RoutingEvidence, registry: SourceRegistry) -> None:
        fields = schema_examples(registry)
        examples = [(label, text) for label, texts in INTENT_EXAMPLES.items() for text in texts]
        key = (self.model, tuple(examples), tuple(fields.items()))
        if key != self._key:
            texts = [text for _, text in examples] + list(fields.values())
            batches = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                batches.append(_normalized(self.embed(batch), len(batch)))
            self._references = np.vstack(batches)
            self._key = key

        query = _normalized(self.embed([evidence.query]), 1)[0]
        scores = self._references @ query
        evidence.vector = query.tolist()
        offset = 0
        for label, texts in INTENT_EXAMPLES.items():
            neighbors = np.sort(scores[offset:offset + len(texts)])
            evidence.similarities[label] = float(neighbors[-2:].mean())
            offset += len(texts)
        if fields:
            best = int(np.argmax(scores[offset:]))
            evidence.schema_match = list(fields)[best]
            evidence.schema_similarity = float(scores[offset + best])
