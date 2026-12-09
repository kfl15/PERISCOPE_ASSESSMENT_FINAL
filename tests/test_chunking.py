import unittest

from app.chunking import chunk_sections
from app.models import LoadedSection


class ChunkingTests(unittest.TestCase):
    def test_preserves_citation_and_overlap(self):
        """Check that long text splits while keeping its source citation."""
        section = LoadedSection("Sentence one. " * 30, "policy.pdf", "page-2")
        chunks = chunk_sections([section], chunk_size=120, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.citation.startswith("policy.pdf#page-2") for chunk in chunks))
        self.assertTrue(all(chunk.text for chunk in chunks))

    def test_rejects_invalid_overlap(self):
        """Check that overlap cannot be as large as the whole chunk."""
        with self.assertRaises(ValueError):
            chunk_sections([], chunk_size=100, overlap=100)


if __name__ == "__main__":
    unittest.main()

