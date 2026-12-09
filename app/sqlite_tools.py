from __future__ import annotations

import re
import sqlite3
import time
from typing import Any

from app.source_registry import SourceRegistry


_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|vacuum|reindex|analyze|transaction|commit|rollback)\b",
    re.IGNORECASE,
)


class ReadOnlySQLiteTool:
    def __init__(self, registry: SourceRegistry, max_rows: int = 50, timeout_seconds: float = 3.0) -> None:
        """Prepare safe database access with row and time limits."""
        self.registry = registry
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def validate_sql(sql: str) -> str:
        """Allow one read-only SQL statement and reject dangerous SQL."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            raise ValueError("SQL query is empty.")
        if ";" in cleaned:
            raise ValueError("Only one SQL statement is allowed.")
        if cleaned.startswith("--") or "/*" in cleaned:
            raise ValueError("SQL comments are not allowed.")
        first_word = re.match(r"[a-zA-Z]+", cleaned)
        if not first_word or first_word.group(0).lower() not in {"select", "with", "pragma", "explain"}:
            raise ValueError("Only read-only SELECT, WITH, PRAGMA, or EXPLAIN queries are allowed.")
        if _FORBIDDEN_SQL.search(cleaned):
            raise ValueError("Potentially mutating SQL is not allowed.")
        return cleaned

    def execute(self, database_id: str, sql: str) -> dict[str, Any]:
        """Run safe SQL on one database and return rows with a citation."""
        database = self.registry.get_database(database_id)
        safe_sql = self.validate_sql(sql)
        uri = f"file:{database.path.resolve()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        deadline = time.monotonic() + self.timeout_seconds

        def should_abort() -> int:
            """Tell SQLite to stop if the query has used too much time."""
            return 1 if time.monotonic() > deadline else 0

        connection.set_progress_handler(should_abort, 10000)
        try:
            cursor = connection.execute(safe_sql)
            rows = cursor.fetchmany(self.max_rows + 1)
            truncated = len(rows) > self.max_rows
            rows = rows[: self.max_rows]
            columns = [item[0] for item in (cursor.description or [])]
            tables = self._referenced_tables(safe_sql, set(database.schema))
            table_part = ",".join(sorted(tables)) if tables else "query"
            return {
                "database_id": database_id,
                "sql": safe_sql,
                "columns": columns,
                "rows": [dict(row) for row in rows],
                "row_count": len(rows),
                "truncated": truncated,
                "citation": f"db:{database.path.name}/{table_part}",
            }
        except sqlite3.Error as exc:
            raise ValueError(f"SQLite query failed: {exc}") from exc
        finally:
            connection.close()

    @staticmethod
    def _referenced_tables(sql: str, tables: set[str]) -> set[str]:
        """Find which known table names appear in the SQL statement."""
        lowered = sql.lower()
        return {table for table in tables if re.search(rf"\b{re.escape(table.lower())}\b", lowered)}

