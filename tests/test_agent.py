import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.agent import AssessmentAgent
from app.config import Settings
from app.models import Chunk
from app.source_registry import SourceRegistry
from app.vector_store import ChromaHybridIndex


def fake_embeddings(texts):
    """Create small predictable vectors so this test does not need a real model."""
    output = []
    for text in texts:
        lowered = text.lower()
        output.append([float("leave" in lowered), float("approval" in lowered), 0.1])
    return output


class FakeCompletions:
    def __init__(self):
        """Start a counter for the fake model calls."""
        self.calls = 0

    def create(self, **_kwargs):
        """Return a tool call first and a cited answer second."""
        self.calls += 1
        if self.calls == 1:
            function = SimpleNamespace(
                name="search_documents",
                arguments=json.dumps({"query": "leave approval", "top_k": 1}),
            )
            tool_call = SimpleNamespace(id="call-1", function=function)
            message = SimpleNamespace(content=None, tool_calls=[tool_call])
        else:
            message = SimpleNamespace(
                content="Manager approval is required [policy.pdf#page-2].",
                tool_calls=[],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeLoanCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            function = SimpleNamespace(
                name="check_eligibility",
                arguments=json.dumps({"app_id": 1007}),
            )
            message = SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(id="loan-call-1", function=function)],
            )
        else:
            # The agent must prefer deterministic tool output over model drift.
            message = SimpleNamespace(content="No, the applicant is ineligible.", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class AgentTests(unittest.TestCase):
    def test_database_rows_are_exposed_as_evidence(self):
        """Check that database results are visible in the final API evidence."""
        result = {
            "database_id": "business",
            "sql": "SELECT total FROM orders",
            "rows": [{"total": 50}],
            "citation": "db:business.db/orders",
        }
        evidence = AssessmentAgent._evidence_from_tool("query_database", result)
        self.assertEqual(evidence[0]["type"], "database_rows")
        self.assertEqual(evidence[0]["rows"], [{"total": 50}])

    def test_tool_loop_returns_grounded_answer_and_citations(self):
        """Check that the agent searches first and then returns the citation."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs, databases = root / "documents", root / "databases"
            docs.mkdir()
            databases.mkdir()
            (docs / "policy.pdf").touch()
            registry = SourceRegistry(docs, databases)
            registry.refresh()
            index = ChromaHybridIndex(
                root / "chroma",
                collection_name="agent_test",
                min_vector_similarity=0.0,
            )
            index.build(
                [Chunk("1", "Leave requires manager approval.", "policy.pdf", "page-2")],
                fake_embeddings,
            )
            client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
            settings = Settings(
                documents_dir=docs,
                databases_dir=databases,
                chroma_path=root / "chroma",
                chroma_collection="agent_test",
            )
            agent = AssessmentAgent(
                client=client,
                settings=settings,
                registry=registry,
                index=index,
                embed_many=fake_embeddings,
            )
            result = agent.answer("Who approves leave?")
            self.assertIn("Manager", result["answer"])
            self.assertEqual(result["citations"], ["policy.pdf#page-2"])
            self.assertEqual(result["evidence"][0]["type"], "document_chunk")
            self.assertEqual(result["evidence"][0]["text"], "Leave requires manager approval.")
            self.assertEqual(result["tool_trace"][0]["tool"], "search_documents")

    def test_loan_tool_result_overrides_model_arithmetic_or_decision_drift(self):
        """Check that application decisions come from deterministic tools, not prose."""
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registry = SourceRegistry(
                project_root / "data" / "documents",
                project_root / "data" / "databases",
            )
            registry.refresh()
            index = ChromaHybridIndex(root / "chroma", collection_name="loan_agent_test")
            client = SimpleNamespace(chat=SimpleNamespace(completions=FakeLoanCompletions()))
            settings = Settings(
                documents_dir=project_root / "data" / "documents",
                databases_dir=project_root / "data" / "databases",
                chroma_path=root / "chroma",
                chroma_collection="loan_agent_test",
            )
            agent = AssessmentAgent(
                client=client,
                settings=settings,
                registry=registry,
                index=index,
                embed_many=fake_embeddings,
            )
            result = agent.answer("Is applicant 1007 eligible for the loan they applied for?")
            self.assertIn("Yes, eligible", result["answer"])
            self.assertIn("9,893", result["answer"])
            self.assertIn("loans.db", result["citations"])
            self.assertEqual(result["tool_trace"][0]["tool"], "check_eligibility")


if __name__ == "__main__":
    unittest.main()
