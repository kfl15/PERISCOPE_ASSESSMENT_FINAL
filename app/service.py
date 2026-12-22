from __future__ import annotations

import threading
from typing import Any

from app.agent import AssessmentAgent
from app.ai_client import create_ai_client, create_embedding_client
from app.chunking import chunk_sections
from app.config import Settings
from app.loaders import UnsupportedDocumentError, load_document
from app.semantic_router import SemanticRouter
from app.source_registry import SourceRegistry
from app.vector_store import ChromaHybridIndex
from app.vision import VisionDescriber


class AssistantService:
    def __init__(self, settings: Settings) -> None:
        """Create the shared models, source registry, and persistent search index."""
        self.settings = settings
        self.client = create_ai_client(settings)
        self.embedding_client = create_embedding_client(settings)
        self.registry = SourceRegistry(settings.documents_dir, settings.databases_dir)
        self.index = ChromaHybridIndex(
            persist_directory=settings.chroma_path,
            collection_name=settings.chroma_collection,
            min_vector_similarity=settings.min_vector_similarity,
            embedding_model=settings.embedding_model,
        )
        self.semantic = SemanticRouter(
            self.index, self.embed_many, settings.embedding_model,
            strict=settings.semantic_strict, batch_size=settings.embedding_batch_size,
        ) if settings.router_mode == "semantic" else None
        self.lock = threading.RLock()
        self.last_ingestion: dict[str, Any] | None = None
        self.last_ingestion_error: str | None = None
        self.registry.refresh()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Send text to the embedding model and return vectors in the right order."""
        response = self.embedding_client.embeddings.create(
            model=self.settings.embedding_model,
            input=texts,
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise ValueError("Embedding response has missing or duplicated indices")
        return [list(item.embedding) for item in ordered]

    def ingest(self) -> dict[str, Any]:
        """Load all documents, create chunks, embed them, and save them in Chroma."""
        with self.lock:
            # Step 1: discover the latest documents and prepare optional vision.
            self.registry.refresh()
            vision = None
            if self.settings.enable_vision and self.settings.vision_model:
                vision = VisionDescriber(self.client, self.settings.vision_model)

            sections = []
            loaded_files: list[str] = []
            warnings: list[str] = []
            # Step 2: use the correct format loader for every document.
            for path in self.registry.documents:
                try:
                    loaded = load_document(
                        path,
                        vision,
                        spreadsheet_rows_per_section=self.settings.spreadsheet_rows_per_chunk,
                        docx_lines_per_section=self.settings.docx_lines_per_chunk,
                    )
                    if not loaded:
                        warnings.append(f"{path.name}: no extractable content")
                        continue
                    sections.extend(loaded)
                    loaded_files.append(path.name)
                except UnsupportedDocumentError as exc:
                    warnings.append(str(exc))
                except Exception as exc:
                    warnings.append(f"{path.name}: loading failed: {exc}")

            # Step 3: convert the loaded sections into final retrieval chunks.
            chunks = chunk_sections(
                sections,
                chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            try:
                # Step 4: create embeddings and persist them with text and metadata.
                self.index.build(
                    chunks,
                    self.embed_many,
                    batch_size=self.settings.embedding_batch_size,
                )
            except Exception as exc:
                # Keep exact-term document retrieval available if the embedding
                # provider is absent or temporarily unavailable.
                if self.settings.semantic_strict:
                    self.last_ingestion_error = type(exc).__name__
                    raise RuntimeError("Strict ingestion requires embeddings") from exc
                message = f"Embedding unavailable; using BM25-only retrieval: {type(exc).__name__}"
                warnings.append(message)
                self.index.build_lexical(chunks, error=type(exc).__name__)

            self.last_ingestion_error = None
            self.last_ingestion = {
                "status": "ready",
                "document_files_discovered": len(self.registry.documents),
                "document_files_loaded": len(loaded_files),
                "loaded_files": loaded_files,
                "sections": len(sections),
                "chunks": len(chunks),
                "databases": list(self.registry.databases),
                "warnings": warnings,
                "vector_store": self.index.storage_info,
            }
            return self.last_ingestion

    def answer(self, question: str, *, top_k: int | None = None) -> dict[str, Any]:
        """Return the agent's answer together with citations and supporting evidence."""
        with self.lock:
            if self.settings.semantic_strict and self.last_ingestion_error:
                raise RuntimeError("Strict routing blocked by a failed ingestion")
            # Databases can be added without rebuilding document embeddings.
            self.registry.refresh()
            agent = AssessmentAgent(
                client=self.client,
                settings=self.settings,
                registry=self.registry,
                index=self.index,
                embed_many=self.embed_many,
                semantic=self.semantic,
            )
            result = agent.answer(question, top_k=top_k)
            if not self.settings.include_debug_trace:
                result["tool_trace"] = []
                result["route"] = None
                result["routing_trace"] = None
            return result

    def direct_search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Return ranked document chunks without asking the chat model."""
        with self.lock:
            hits = self.index.search(query, self.embed_many, top_k or self.settings.retrieval_top_k)
            if self.settings.semantic_strict and (not self.index.dense_available or self.index.last_dense_error):
                raise RuntimeError("Strict retrieval requires a successful dense search")
            return [
                {
                    "citation": hit.chunk.citation,
                    "text": hit.chunk.text,
                    "score": hit.score,
                    "vector_score": hit.vector_score,
                    "lexical_score": hit.lexical_score,
                }
                for hit in hits
            ]

    def chunks(self) -> list[dict[str, Any]]:
        """Return simple details about every indexed chunk for inspection."""
        return [
            {
                "chunk_id": chunk.chunk_id,
                "citation": chunk.citation,
                "words": len(chunk.text.split()),
                "characters": len(chunk.text),
                "metadata": chunk.metadata,
                "preview": chunk.text[:220],
            }
            for chunk in self.index.chunks
        ]

    def health(self) -> dict[str, Any]:
        """Return the current provider, source, ingestion, and index status."""
        error = self.semantic.last_error if self.semantic else None
        degraded = bool(error or self.last_ingestion_error or self.index.last_dense_error
                        or (self.index.size and not self.index.dense_available))
        return {
            "status": "degraded" if degraded else "ready",
            "router_mode": self.settings.router_mode,
            "semantic_strict": self.settings.semantic_strict,
            "semantic_error": error,
            "last_semantic_query": self.semantic.last_status if self.semantic else "disabled",
            "lexical_available": bool(self.index.size),
            "provider": {
                "chat_base_url": self.settings.ai_base_url,
                "chat_model": self.settings.chat_model,
                "embedding_base_url": (
                    self.settings.embedding_base_url or self.settings.ai_base_url
                ),
                "embedding_model": self.settings.embedding_model,
                "vision_model": self.settings.vision_model if self.settings.enable_vision else None,
            },
            "indexed_chunks": self.index.size,
            "vector_store": self.index.storage_info,
            "documents": [path.name for path in self.registry.documents],
            "databases": list(self.registry.databases),
            "last_ingestion": self.last_ingestion,
            "last_ingestion_error": self.last_ingestion_error,
        }

