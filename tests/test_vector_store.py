import tempfile
import unittest
from pathlib import Path

from app.models import Chunk
from app.vector_store import ChromaHybridIndex
from app.vector_store import tokenize


def fake_embeddings(texts):
    """Create predictable vectors for retrieval tests without a real model."""
    vectors = []
    for text in texts:
        lower = text.lower()
        vectors.append([
            float(lower.count("leave")),
            float(lower.count("invoice")),
            float(lower.count("safety")),
            0.1,
        ])
    return vectors


class VectorStoreTests(unittest.TestCase):
    def test_tokenizer_preserves_bangla_words(self):
        self.assertIn("ব্যক্তিগত", tokenize("ব্যক্তিগত ঋণের সর্বনিম্ন আয়"))
        self.assertIn("ঋণের", tokenize("ব্যক্তিগত ঋণের সর্বনিম্ন আয়"))

    def test_hybrid_search_returns_relevant_citation(self):
        """Check that hybrid search returns the most relevant cited chunk."""
        with tempfile.TemporaryDirectory() as temp:
            chunks = [
                Chunk("1", "Annual leave needs manager approval.", "hr.pdf", "page-1"),
                Chunk("2", "Invoice INV-991 is unpaid.", "finance.txt", "document"),
            ]
            index = ChromaHybridIndex(
                Path(temp) / "chroma",
                collection_name="hybrid_search_test",
                min_vector_similarity=0.0,
            )
            index.build(chunks, fake_embeddings)
            hits = index.search("Who approves leave?", fake_embeddings, top_k=1)
            self.assertEqual(hits[0].chunk.citation, "hr.pdf#page-1")
            self.assertGreaterEqual(hits[0].vector_score, 0.0)
            self.assertGreater(hits[0].lexical_score, 0.0)

    def test_persisted_chunks_are_restored(self):
        """Check that Chroma chunks and metadata survive an app restart."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "chroma"
            chunks = [
                Chunk(
                    "persist-1",
                    "Safety code ZX-42.",
                    "safety.txt",
                    "document",
                    {"department": "operations"},
                )
            ]
            first = ChromaHybridIndex(path, collection_name="persistence_test")
            first.build(chunks, fake_embeddings)

            restored = ChromaHybridIndex(path, collection_name="persistence_test")
            self.assertEqual(restored.size, 1)
            self.assertEqual(restored.chunks[0].citation, "safety.txt#document")
            self.assertEqual(restored.chunks[0].metadata["department"], "operations")
            hits = restored.search("ZX-42", fake_embeddings, top_k=1)
            self.assertEqual(hits[0].chunk.chunk_id, "persist-1")

    def test_rebuild_removes_stale_chunks_and_accepts_new_dimensions(self):
        """Check that rebuilding removes old data and accepts a new vector size."""
        with tempfile.TemporaryDirectory() as temp:
            index = ChromaHybridIndex(
                Path(temp) / "chroma",
                collection_name="rebuild_test",
            )
            index.build(
                [
                    Chunk("old-1", "Old alpha record.", "old.txt", "line-1"),
                    Chunk("old-2", "Old beta record.", "old.txt", "line-2"),
                ],
                fake_embeddings,
            )
            def new_embeddings(texts):
                """Return two-number vectors to imitate a different model."""
                return [[1.0, 0.5] for _ in texts]

            index.build(
                [Chunk("new-1", "New gamma record.", "new.txt", "line-1")],
                new_embeddings,
            )
            self.assertEqual(index.size, 1)
            self.assertEqual(index.collection.count(), 1)
            self.assertEqual(index.chunks[0].chunk_id, "new-1")

    def test_lexical_only_index_persists_without_calling_embeddings(self):
        """Check that BM25 remains available across restarts without embeddings."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "chroma"
            chunks = [
                Chunk(
                    "lexical-1",
                    "Personal loan approval requires a minimum credit score.",
                    "policy.txt",
                    "section-2",
                )
            ]
            index = ChromaHybridIndex(path, collection_name="lexical_only_test")
            index.build_lexical(chunks, error="embedding provider unavailable")

            def unavailable(_texts):
                raise AssertionError("Lexical-only search must not call embeddings")

            hits = index.search("minimum credit score", unavailable, top_k=1)
            self.assertEqual(hits[0].chunk.chunk_id, "lexical-1")
            self.assertEqual(hits[0].vector_score, -1.0)
            self.assertFalse(index.storage_info["dense_available"])

            restored = ChromaHybridIndex(path, collection_name="lexical_only_test")
            restored_hits = restored.search("credit score", unavailable, top_k=1)
            self.assertEqual(restored_hits[0].chunk.chunk_id, "lexical-1")
            self.assertFalse(restored.dense_available)

    def test_query_embedding_failure_degrades_to_bm25(self):
        """Check that a temporary embedding outage does not break exact search."""
        with tempfile.TemporaryDirectory() as temp:
            index = ChromaHybridIndex(
                Path(temp) / "chroma",
                collection_name="query_fallback_test",
            )
            index.build(
                [Chunk("fallback-1", "Collateral LTV limit is 70 percent.", "rules.md", "section-2")],
                fake_embeddings,
            )

            def unavailable(_texts):
                raise RuntimeError("temporary embedding outage")

            hits = index.search("collateral LTV limit", unavailable, top_k=1)
            self.assertEqual(hits[0].chunk.chunk_id, "fallback-1")
            self.assertIn("temporary embedding outage", index.last_dense_error or "")


if __name__ == "__main__":
    unittest.main()

