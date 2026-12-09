import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.source_registry import SourceRegistry
from app.sqlite_tools import ReadOnlySQLiteTool


class SQLiteToolTests(unittest.TestCase):
    def setUp(self):
        """Create a temporary SQLite database before each test."""
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        docs = root / "documents"
        databases = root / "databases"
        docs.mkdir()
        databases.mkdir()
        path = databases / "business.db"
        connection = sqlite3.connect(path)
        connection.execute("CREATE TABLE orders (id INTEGER, amount REAL, status TEXT)")
        connection.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(1, 20.0, "paid"), (2, 30.0, "paid"), (3, 10.0, "open")],
        )
        connection.commit()
        connection.close()
        self.registry = SourceRegistry(docs, databases)
        self.registry.refresh()
        self.tool = ReadOnlySQLiteTool(self.registry, max_rows=10)

    def tearDown(self):
        """Remove the temporary files after each test."""
        self.temp.cleanup()

    def test_reads_and_cites_rows(self):
        """Check that safe SQL returns rows and a database citation."""
        result = self.tool.execute(
            "business",
            "SELECT status, SUM(amount) AS total FROM orders GROUP BY status ORDER BY status",
        )
        self.assertEqual(result["row_count"], 2)
        self.assertIn("business.db/orders", result["citation"])

    def test_blocks_mutation(self):
        """Check that data-changing SQL is rejected."""
        with self.assertRaises(ValueError):
            self.tool.execute("business", "DELETE FROM orders")

    def test_blocks_multiple_statements(self):
        """Check that more than one SQL statement is rejected."""
        with self.assertRaises(ValueError):
            self.tool.execute("business", "SELECT * FROM orders; DROP TABLE orders")


if __name__ == "__main__":
    unittest.main()

