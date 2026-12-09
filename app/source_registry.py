from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.loaders import discover_documents


SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}


def _safe_id(value: str) -> str:
    """Turn a database filename into a simple safe ID."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
    return cleaned or "database"


def quote_identifier(value: str) -> str:
    """Quote a SQLite table or column name safely."""
    return '"' + value.replace('"', '""') + '"'


@dataclass(frozen=True)
class DatabaseSource:
    source_id: str
    path: Path
    schema: dict[str, list[dict[str, str]]]

    def schema_text(self) -> str:
        """Describe this database's tables and columns as readable text."""
        lines = [f"DATABASE {self.source_id} ({self.path.name})"]
        for table, columns in self.schema.items():
            column_text = ", ".join(f"{item['name']} {item['type']}".strip() for item in columns)
            lines.append(f"- {table}({column_text})")
        return "\n".join(lines)


class SourceRegistry:
    def __init__(self, documents_dir: Path, databases_dir: Path) -> None:
        """Remember where documents and SQLite databases should be discovered."""
        self.documents_dir = documents_dir
        self.databases_dir = databases_dir
        self.documents: list[Path] = []
        self.databases: dict[str, DatabaseSource] = {}

    def refresh(self) -> None:
        """Scan the source folders again and rebuild the in-memory source list."""
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.databases_dir.mkdir(parents=True, exist_ok=True)
        self.documents = discover_documents(self.documents_dir)
        self.databases = {}
        used_ids: set[str] = set()
        for path in sorted(self.databases_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SQLITE_EXTENSIONS:
                continue
            base_id = _safe_id(path.stem)
            source_id = base_id
            counter = 2
            while source_id in used_ids:
                source_id = f"{base_id}_{counter}"
                counter += 1
            used_ids.add(source_id)
            self.databases[source_id] = DatabaseSource(source_id, path, self._inspect_schema(path))

    @staticmethod
    def _inspect_schema(path: Path) -> dict[str, list[dict[str, str]]]:
        """Open a SQLite file read-only and list its tables and columns."""
        uri = f"file:{path.resolve()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            table_rows = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            schema: dict[str, list[dict[str, str]]] = {}
            for (table,) in table_rows:
                columns = connection.execute(f"PRAGMA table_info({quote_identifier(table)})").fetchall()
                schema[table] = [
                    {"name": str(row[1]), "type": str(row[2] or "")}
                    for row in columns
                ]
            return schema
        finally:
            connection.close()

    def get_database(self, source_id: str) -> DatabaseSource:
        """Return one registered database or explain that its ID is unknown."""
        try:
            return self.databases[source_id]
        except KeyError as exc:
            raise KeyError(
                f"Unknown database_id '{source_id}'. Available: {', '.join(self.databases) or 'none'}"
            ) from exc

    def database_catalog(self) -> list[dict[str, Any]]:
        """Return database names and schemas in a JSON-friendly list."""
        return [
            {
                "database_id": database.source_id,
                "filename": database.path.name,
                "tables": database.schema,
            }
            for database in self.databases.values()
        ]

    def schema_prompt(self) -> str:
        """Combine all database schemas into text that an AI model can read."""
        if not self.databases:
            return "No SQLite databases are loaded."
        return "\n\n".join(database.schema_text() for database in self.databases.values())

