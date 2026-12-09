import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.service import AssistantService


class ServiceFallbackTests(unittest.TestCase):
    def test_ingestion_falls_back_to_lexical_search(self):
        """Check that an embedding failure produces a usable BM25 index."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            documents = root / "documents"
            databases = root / "databases"
            documents.mkdir()
            databases.mkdir()
            (documents / "policy.txt").write_text(
                "The minimum credit score for a Personal Loan is 650.",
                encoding="utf-8",
            )
            settings = Settings(
                ai_base_url="http://127.0.0.1:1/v1",
                ai_api_key="test-key",
                chat_model="test-chat",
                embedding_base_url="http://127.0.0.1:2/v1",
                embedding_api_key="test-key",
                embedding_model="missing-embed",
                vision_model="test-vision",
                documents_dir=documents,
                databases_dir=databases,
                chroma_path=root / "chroma",
                chroma_collection="service_fallback_test",
                enable_vision=False,
            )
            service = AssistantService(settings)

            def unavailable(_texts):
                raise RuntimeError("embedding endpoint unavailable")

            service.embed_many = unavailable
            result = service.ingest()
            self.assertEqual(result["chunks"], 1)
            self.assertEqual(result["vector_store"]["mode"], "lexical_only")
            self.assertTrue(any("BM25-only" in item for item in result["warnings"]))
            hits = service.direct_search("minimum credit score", top_k=1)
            self.assertEqual(hits[0]["citation"], "policy.txt#document")


if __name__ == "__main__":
    unittest.main()
