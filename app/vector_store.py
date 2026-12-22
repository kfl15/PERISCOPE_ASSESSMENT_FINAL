from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

from app.models import Chunk, SearchHit


EmbedMany = Callable[[list[str]], list[list[float]]]
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with", "you",
}


def tokenize(text: str) -> list[str]:
    """Turn text into useful lowercase words for BM25 matching."""
    # Python's ``\w`` excludes combining marks used inside Bangla words. Scan
    # Unicode categories directly so letters, numbers, and their marks stay in
    # the same token.
    raw_tokens: list[str] = []
    current: list[str] = []
    for character in text or "":
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"}:
            current.append(character)
        elif character in {"-", "'", "’"} and current:
            current.append(character)
        elif current:
            raw_tokens.append("".join(current).rstrip("-'’"))
            current = []
    if current:
        raw_tokens.append("".join(current).rstrip("-'’"))
    return [
        token.lower() for token in raw_tokens
        if token.lower() not in _STOPWORDS and len(token) > 1
    ]


class ChromaHybridIndex:
    """Persistent Chroma dense retrieval plus local BM25 and reciprocal-rank fusion."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "assessment_documents",
        min_vector_similarity: float = 0.12,
        embedding_model: str | None = None,
    ) -> None:
        """Open persistent Chroma storage and prepare the BM25 information."""
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.min_vector_similarity = min_vector_similarity
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._get_or_create_collection()
        self.chunks: list[Chunk] = []
        self._chunk_by_id: dict[str, Chunk] = {}
        self._tokens: list[list[str]] = []
        self._document_frequency: Counter[str] = Counter()
        self._average_length = 0.0
        self.dense_available = False
        self.last_dense_error: str | None = None
        self._restore_persisted_chunks()

    def _get_or_create_collection(self):
        """Open the Chroma collection or create it with cosine search."""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"purpose": "assessment document chunks"},
        )

    def _recreate_collection(self) -> None:
        """Replace the old collection with a new empty collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_or_create_collection()

    @property
    def size(self) -> int:
        """Return how many document chunks are currently indexed."""
        return len(self.chunks)

    @property
    def storage_info(self) -> dict[str, Any]:
        """Describe the search storage in a form the API can return."""
        return {
            "backend": "chroma",
            "persistence": "disk",
            "path": str(self.persist_directory),
            "collection": self.collection_name,
            "chunks": self.size,
            "mode": "hybrid" if self.dense_available else "lexical_only",
            "dense_available": self.dense_available,
            "dense_index": (
                "cosine vector search" if self.dense_available else "unavailable"
            ),
            "last_dense_error": "Dense retrieval unavailable" if self.last_dense_error else None,
            "lexical_index": "BM25 in process",
            "fusion": "reciprocal-rank fusion" if self.dense_available else "BM25 only",
        }

    @staticmethod
    def _chroma_metadata(chunk: Chunk, *, dense_available: bool = True) -> dict[str, str]:
        """Convert a chunk's source information into Chroma metadata."""
        return {
            "source_name": chunk.source_name,
            "location": chunk.location,
            "metadata_json": json.dumps(chunk.metadata, default=str, sort_keys=True),
            "dense_available": "1" if dense_available else "0",
        }

    @staticmethod
    def _chunk_from_record(
        chunk_id: str,
        document: str,
        metadata: dict[str, Any] | None,
    ) -> Chunk:
        """Rebuild a normal Chunk object from one stored Chroma record."""
        stored = metadata or {}
        raw_metadata = stored.get("metadata_json", "{}")
        try:
            parsed_metadata = json.loads(raw_metadata) if isinstance(raw_metadata, str) else {}
        except json.JSONDecodeError:
            parsed_metadata = {}
        if not isinstance(parsed_metadata, dict):
            parsed_metadata = {}
        return Chunk(
            chunk_id=chunk_id,
            text=document,
            source_name=str(stored.get("source_name", "unknown-source")),
            location=str(stored.get("location", "")),
            metadata=parsed_metadata,
        )

    def _restore_persisted_chunks(self) -> None:
        """Load previously saved chunks from Chroma when the app starts."""
        if self.collection.count() == 0:
            self._set_chunks([])
            return
        records = self.collection.get(include=["documents", "metadatas"])
        ids = records.get("ids") or []
        documents = records.get("documents") or []
        metadatas = records.get("metadatas") or []
        self.dense_available = all(
            not isinstance(metadata, dict)
            or metadata.get("dense_available", "1") == "1"
            for metadata in metadatas
        )
        stored_model = (self.collection.metadata or {}).get("embedding_model")
        if self.dense_available and self.embedding_model and stored_model and stored_model != self.embedding_model:
            self.dense_available = False
            self.last_dense_error = "Embedding model differs. Rebuild index."
        chunks = [
            self._chunk_from_record(str(chunk_id), str(document or ""), metadata)
            for chunk_id, document, metadata in zip(ids, documents, metadatas)
        ]
        self._set_chunks(chunks)

    def _set_chunks(self, chunks: list[Chunk]) -> None:
        """Keep chunks in memory and prepare their word statistics for BM25."""
        self.chunks = list(chunks)
        self._chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self._tokens = [tokenize(chunk.text) for chunk in chunks]
        self._document_frequency = Counter()
        for tokens in self._tokens:
            self._document_frequency.update(set(tokens))
        self._average_length = sum(map(len, self._tokens)) / max(len(self._tokens), 1)

    def clear(self) -> None:
        """Remove all indexed chunks from Chroma and memory."""
        self._recreate_collection()
        self._set_chunks([])
        self.dense_available = False
        self.last_dense_error = None

    def build_lexical(self, chunks: list[Chunk], *, error: str | None = None) -> None:
        """Persist chunks with placeholder vectors and enable BM25-only search."""
        if not chunks:
            self.clear()
            return
        self._recreate_collection()
        batch_size = self.client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start: start + batch_size]
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch_chunks],
                embeddings=[[1.0] for _ in batch_chunks],
                documents=[chunk.text for chunk in batch_chunks],
                metadatas=[
                    self._chroma_metadata(chunk, dense_available=False)
                    for chunk in batch_chunks
                ],
            )
        self._set_chunks(chunks)
        self.dense_available = False
        self.last_dense_error = error

    def build(self, chunks: list[Chunk], embed_many: EmbedMany, batch_size: int = 32) -> None:
        """Embed all chunks, save them in Chroma, and rebuild BM25 data."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not chunks:
            self.clear()
            return

        embeddings: list[list[float]] = []
        for start in range(0, len(chunks), batch_size):
            texts = [chunk.text for chunk in chunks[start: start + batch_size]]
            batch = embed_many(texts)
            if len(batch) != len(texts):
                raise RuntimeError("Embedding endpoint returned an unexpected number of vectors.")
            embeddings.extend(batch)

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks) or matrix.shape[1] == 0:
            raise RuntimeError("Embedding endpoint returned invalid vector dimensions.")
        if not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise RuntimeError("Embedding endpoint returned a zero or non-finite vector.")

        # Recreate only after all embeddings succeed. This removes stale records and
        # allows a different onsite embedding model to use a different vector size.
        self._recreate_collection()
        if self.embedding_model:
            self.collection.modify(metadata={"embedding_model": self.embedding_model})
        chroma_batch_size = min(batch_size, self.client.get_max_batch_size())
        for start in range(0, len(chunks), chroma_batch_size):
            batch_chunks = chunks[start: start + chroma_batch_size]
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch_chunks],
                embeddings=matrix[start: start + chroma_batch_size].tolist(),
                documents=[chunk.text for chunk in batch_chunks],
                metadatas=[
                    self._chroma_metadata(chunk, dense_available=True)
                    for chunk in batch_chunks
                ],
            )
        self._set_chunks(chunks)
        self.dense_available = True
        self.last_dense_error = None

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        """Give every chunk an exact-word relevance score for the query."""
        count = len(self._tokens)
        scores = np.zeros(count, dtype=np.float32)
        if not query_tokens or not count:
            return scores
        k1, b = 1.5, 0.75
        for index, tokens in enumerate(self._tokens):
            frequencies = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self._document_frequency.get(term, 0)
                inverse_frequency = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1 - b + b * length / max(self._average_length, 1.0))
                score += inverse_frequency * frequency * (k1 + 1) / max(denominator, 1e-12)
            scores[index] = score
        return scores

    def search(self, query: str, embed_many: EmbedMany, top_k: int = 5,
               *, query_vector: list[float] | None = None) -> list[SearchHit]:
        """Combine vector and BM25 rankings and return the best chunks."""
        # Step 1: embed the question and find semantic matches in Chroma when
        # available. A provider outage degrades this request to BM25 instead of
        # taking the complete assistant offline.
        if not self.chunks:
            return []
        candidate_count = min(self.size, max(top_k * 4, 20))
        dense_ids: list[str] = []
        dense_distances: list[float] = []
        if self.dense_available:
            try:
                query_embeddings = [query_vector] if query_vector is not None else embed_many([query])
                if len(query_embeddings) != 1 or not query_embeddings[0]:
                    raise RuntimeError("Embedding endpoint returned an invalid query vector.")
                vector = np.asarray(query_embeddings[0], dtype=np.float32)
                if vector.ndim != 1 or not np.isfinite(vector).all() or not np.linalg.norm(vector):
                    raise ValueError("Invalid query vector")
                dense_results = self.collection.query(
                    query_embeddings=[query_embeddings[0]],
                    n_results=candidate_count,
                    include=["distances"],
                )
                dense_ids = (dense_results.get("ids") or [[]])[0]
                dense_distances = (dense_results.get("distances") or [[]])[0]
                self.last_dense_error = None
            except Exception as exc:
                self.last_dense_error = str(exc)
        dense_rank = {
            str(chunk_id): rank
            for rank, chunk_id in enumerate(dense_ids, start=1)
            if 1.0 - dense_distances[rank - 1] >= self.min_vector_similarity
        }
        # The collection uses cosine distance, where similarity = 1 - distance.
        dense_scores = {
            str(chunk_id): 1.0 - float(distance)
            for chunk_id, distance in zip(dense_ids, dense_distances)
        }

        # Step 2: independently rank chunks by exact-word BM25 matching.
        lexical_scores_array = self._bm25_scores(tokenize(query))
        lexical_order = np.argsort(-lexical_scores_array, kind="stable")[:candidate_count]
        lexical_rank = {
            self.chunks[int(index)].chunk_id: rank
            for rank, index in enumerate(lexical_order, start=1)
            if lexical_scores_array[index] > 0
        }
        lexical_scores = {
            chunk.chunk_id: float(lexical_scores_array[index])
            for index, chunk in enumerate(self.chunks)
        }

        # Step 3: join both rankings by chunk ID and combine them with RRF.
        candidates = set(dense_rank) | set(lexical_rank)
        scored: list[tuple[str, float]] = []
        for chunk_id in candidates:
            rrf = sum(1 / (60 + ranks[chunk_id]) for ranks in (dense_rank, lexical_rank)
                      if chunk_id in ranks)
            scored.append((chunk_id, rrf))
        scored.sort(
            key=lambda item: (
                -item[1],
                -dense_scores.get(item[0], -1.0),
                -lexical_scores.get(item[0], 0.0),
            )
        )

        return [
            SearchHit(
                chunk=self._chunk_by_id[chunk_id],
                score=round(score, 6),
                vector_score=round(dense_scores.get(chunk_id, -1.0), 6),
                lexical_score=round(lexical_scores.get(chunk_id, 0.0), 6),
            )
            for chunk_id, score in scored[:top_k]
        ]
