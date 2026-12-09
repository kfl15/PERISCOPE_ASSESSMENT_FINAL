from __future__ import annotations

import re

from app.models import RouteDecision
from app.source_registry import SourceRegistry
from app.vector_store import tokenize


_CONVERSATION = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good morning|good afternoon|good evening|bye)[.! ]*$",
    re.IGNORECASE,
)
_DATABASE_TERMS = {
    "count", "total", "average", "sum", "maximum", "minimum", "record", "row", "table",
    "database", "latest", "earliest", "list", "how many", "compare", "group", "per",
}
_DOCUMENT_TERMS = {
    "policy", "document", "pdf", "guideline", "procedure", "rule", "according", "manual",
    "report", "section", "page", "stated", "mentioned", "describe", "explain",
}
_APPLICATION_ID = re.compile(r"\b(10\d{2})\b")
_LOAN_TERMS = {
    "applicant", "application", "eligible", "eligibility", "emi", "dbr",
    "আবেদন", "আবেদনকারী", "যোগ্য", "কিস্তি",
}


class QueryRouter:
    """Deterministic intent/source hint; the LLM still makes the final tool choice."""

    def plan(self, query: str, registry: SourceRegistry, has_documents: bool) -> RouteDecision:
        """Give the agent a simple hint about which source type to search first."""
        if _CONVERSATION.match(query):
            return RouteDecision("conversation", "Simple conversational message; tools are unnecessary.")

        lowered = query.lower()
        if _APPLICATION_ID.search(query) and any(term in lowered for term in _LOAN_TERMS):
            return RouteDecision(
                "loan",
                "An application ID and loan-decision term require deterministic loan tools.",
            )
        query_tokens = set(tokenize(query))
        database_score = sum(1 for term in _DATABASE_TERMS if term in lowered)
        document_score = sum(1 for term in _DOCUMENT_TERMS if term in lowered)

        for database in registry.databases.values():
            schema_tokens = set(tokenize(database.schema_text()))
            database_score += 2.0 * len(query_tokens & schema_tokens)
        for document in registry.documents:
            document_score += 1.5 * len(query_tokens & set(tokenize(document.stem)))

        if not registry.databases and has_documents:
            intent, reason = "documents", "Only document sources are available."
        elif not has_documents and registry.databases:
            intent, reason = "database", "Only database sources are available."
        elif database_score >= document_score + 2:
            intent, reason = "database", "Query terms strongly match database schema or aggregation language."
        elif document_score >= database_score + 2:
            intent, reason = "documents", "Query terms strongly match document or policy language."
        else:
            intent, reason = "hybrid", "The source is ambiguous; let the tool-calling model inspect both."
        return RouteDecision(
            intent=intent,
            reason=reason,
            document_score=float(document_score),
            database_score=float(database_score),
        )
