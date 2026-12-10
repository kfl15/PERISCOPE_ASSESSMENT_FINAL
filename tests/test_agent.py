import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.agent import AssessmentAgent
from app.config import Settings
from app.models import Chunk, RouteDecision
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
        """Return one cited synthesis answer for the direct document path."""
        self.calls += 1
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


class FakeDatabaseCompletions:
    def __init__(self):
        self.calls = 0
        self.exposed_tools = []

    def create(self, **kwargs):
        self.calls += 1
        self.exposed_tools.append(
            [item["function"]["name"] for item in kwargs.get("tools", [])]
        )
        if self.calls == 1:
            function = SimpleNamespace(name="inspect_databases", arguments="{}")
            message = SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(id="db-call-1", function=function)],
            )
        elif self.calls == 2:
            function = SimpleNamespace(
                name="query_database",
                arguments=json.dumps(
                    {
                        "database_id": "loans",
                        "sql": "SELECT COUNT(*) AS total FROM applications",
                    }
                ),
            )
            message = SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(id="db-call-2", function=function)],
            )
        else:
            message = SimpleNamespace(
                content="There are 50 applications [db:loans.db/applications].",
                tool_calls=[],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeResolverCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        message = SimpleNamespace(
            content=json.dumps(
                {
                    "interpreted_question": "Is applicant 1007 eligible?",
                    "predicted_intent": "loan",
                    "preserved_terms": ["1007"],
                    "summary": "Corrected two spelling errors.",
                    "confidence": 0.95,
                }
            ),
            tool_calls=[],
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class AgentTests(unittest.TestCase):
    def test_bangla_document_query_adds_search_aliases(self):
        query = AssessmentAgent._document_query(
            "ব্যক্তিগত ঋণের জন্য সর্বনিম্ন মাসিক আয় কত?"
        )
        self.assertIn("personal loan", query)
        self.assertIn("minimum", query)
        self.assertIn("monthly income", query)

    def test_unknown_explicit_loan_product_is_not_substituted(self):
        results = [{"text": "The Personal Loan rate is 11.5%."}]
        self.assertTrue(
            AssessmentAgent._missing_loan_product(
                "What is the rate for a home loan?",
                results,
            )
        )
        self.assertFalse(
            AssessmentAgent._missing_loan_product(
                "What is the rate for a personal loan?",
                results,
            )
        )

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
            self.assertEqual(result["routing_trace"]["strategy"], "direct")
            self.assertEqual(result["routing_trace"]["model_call_count"], 1)
            self.assertEqual(result["routing_trace"]["tool_call_count"], 1)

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
            self.assertEqual(client.chat.completions.calls, 0)
            self.assertEqual(result["routing_trace"]["strategy"], "direct")
            self.assertEqual(result["routing_trace"]["model_call_count"], 0)

    def test_disallowed_tool_is_rejected_before_execution(self):
        with self.assertRaisesRegex(ValueError, "not allowed"):
            AssessmentAgent._execute_tool(
                object(),
                "query_database",
                {"database_id": "loans", "sql": "SELECT 1"},
                5,
                allowed_tools={"search_documents"},
            )

    def test_database_route_exposes_only_read_only_database_tools(self):
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registry = SourceRegistry(
                project_root / "data" / "documents",
                project_root / "data" / "databases",
            )
            registry.refresh()
            index = ChromaHybridIndex(root / "chroma", collection_name="database_agent_test")
            completions = FakeDatabaseCompletions()
            client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            settings = Settings(
                documents_dir=project_root / "data" / "documents",
                databases_dir=project_root / "data" / "databases",
                chroma_path=root / "chroma",
                chroma_collection="database_agent_test",
            )
            agent = AssessmentAgent(
                client=client,
                settings=settings,
                registry=registry,
                index=index,
                embed_many=fake_embeddings,
            )
            result = agent.answer("How many applications are in the database?")
            expected = ["inspect_databases", "query_database"]
            self.assertTrue(all(tools == expected for tools in completions.exposed_tools[:2]))
            self.assertEqual(result["routing_trace"]["strategy"], "restricted_agent")
            self.assertEqual(result["routing_trace"]["executed_tools"], expected)
            self.assertIn("50", result["answer"])

    def test_fallback_invokes_full_agent_once(self):
        agent = object.__new__(AssessmentAgent)
        agent.settings = SimpleNamespace(router_fallback_enabled=True)
        route = RouteDecision(
            intent="documents",
            reason="test",
            strategy="direct",
            primary_tool="search_documents",
            allowed_tools=("search_documents",),
        )
        fallback_result = {
            "answer": "Recovered.",
            "citations": [],
            "status": "answered",
            "evidence": [{"type": "test"}],
            "route": {},
            "tool_trace": [],
            "_model_calls": 1,
        }
        with patch.object(agent, "_run_agent_loop", return_value=fallback_result) as run:
            result = agent._fallback(
                "original question",
                route,
                5,
                reason="empty evidence",
                prior_trace=[],
                prior_model_calls=0,
            )
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], "original question")
        self.assertTrue(result["_fallback_used"])
        self.assertEqual(result["_fallback_reason"], "empty evidence")

    def test_validated_interpretation_is_shown_before_direct_answer(self):
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registry = SourceRegistry(
                project_root / "data" / "documents",
                project_root / "data" / "databases",
            )
            registry.refresh()
            index = ChromaHybridIndex(root / "chroma", collection_name="resolver_agent_test")
            index.build(
                [Chunk("1", "Loan policy evidence.", "policy.txt", "document")],
                fake_embeddings,
            )
            completions = FakeResolverCompletions()
            client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            settings = Settings(
                documents_dir=project_root / "data" / "documents",
                databases_dir=project_root / "data" / "databases",
                chroma_path=root / "chroma",
                chroma_collection="resolver_agent_test",
            )
            agent = AssessmentAgent(
                client=client,
                settings=settings,
                registry=registry,
                index=index,
                embed_many=fake_embeddings,
            )
            result = agent.answer("Is aplicant 1007 eligble?")
            self.assertTrue(result["answer"].startswith("Interpreted as:"))
            self.assertIn("Yes, eligible", result["answer"])
            self.assertEqual(completions.calls, 1)
            self.assertTrue(result["routing_trace"]["resolver_accepted"])
            self.assertEqual(result["routing_trace"]["model_call_count"], 1)


if __name__ == "__main__":
    unittest.main()
