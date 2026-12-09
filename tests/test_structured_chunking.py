import tempfile
import unittest
import zipfile
from pathlib import Path

from app.chunking import chunk_sections
from app.loaders import _group_rows, load_document


class StructuredChunkingTests(unittest.TestCase):
    def test_each_spreadsheet_row_is_atomic_chunk(self):
        """Check that each spreadsheet row stays as one complete chunk."""
        rows = [[f"column_{index}" for index in range(10)]]
        rows.extend([[f"r{row}c{column}" for column in range(10)] for row in range(10)])
        sections = _group_rows("sample.xlsx", "Data", rows, rows_per_section=1)
        chunks = chunk_sections(sections, chunk_size=50, overlap=10)
        self.assertEqual(len(chunks), 10)
        self.assertTrue(all(chunk.metadata["preserve_as_chunk"] for chunk in chunks))

    def test_docx_splits_after_fifty_lines(self):
        """Check that a Word document is grouped after every fifty lines."""
        namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        line_xml = []
        for index in range(60):
            words = f"Line {index + 1:02d} has exactly ten words for reliable testing today."
            self.assertEqual(len(words.split()), 10)
            line_xml.append(f"<w:r><w:t>{words}</w:t></w:r>")
            if index < 59:
                line_xml.append("<w:r><w:br/></w:r>")
        xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document xmlns:w="{namespace}"><w:body><w:p>'
            + "".join(line_xml)
            + "</w:p></w:body></w:document>"
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)
            sections = load_document(path, docx_lines_per_section=50)
        chunks = chunk_sections(sections, chunk_size=100, overlap=10)
        self.assertEqual([len(chunk.text.split()) for chunk in chunks], [500, 100])
        self.assertEqual(
            [chunk.location for chunk in chunks],
            ["lines-1-50", "lines-51-60"],
        )


if __name__ == "__main__":
    unittest.main()
