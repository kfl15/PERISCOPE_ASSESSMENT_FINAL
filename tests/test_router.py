import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.router import QueryRouter, extract_application_id


def source_registry():
    schema_text = (
        "DATABASE loans (loans.db)\n"
        "- applications(app_id INTEGER, credit_score INTEGER, "
        "requested_amount INTEGER, branch TEXT)"
    )
    database = SimpleNamespace(schema_text=lambda: schema_text)
    return SimpleNamespace(
        documents=[
            Path("D01_Credit_Policy.pdf"),
            Path("D02_Personal_Loan_Product_Sheet.md"),
        ],
        databases={"loans": database},
        schema_prompt=lambda: schema_text,
    )


class FakeResolverCompletions:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        message = SimpleNamespace(content=json.dumps(self.payload), tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeRawResolverCompletions:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        message = SimpleNamespace(content=self.content, tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class RouterV2Tests(unittest.TestCase):
    def setUp(self):
        self.registry = source_registry()

    def test_generalized_application_id_requires_clear_context(self):
        self.assertEqual(extract_application_id("Is applicant 9001 eligible?"), 9001)
        self.assertEqual(extract_application_id("application ID: 25001"), 25001)
        self.assertEqual(extract_application_id("আবেদনকারী ১০০৭ যোগ্য?"), 1007)
        self.assertIsNone(extract_application_id("BDT 500000 at 11% for 36 months"))
        self.assertIsNone(extract_application_id("application amount 500000"))

    def test_explicit_id_and_decision_term_take_direct_loan_path(self):
        decision = QueryRouter(resolver_enabled=False).plan(
            "Is applicant 9001 eligible?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(decision.intent, "loan")
        self.assertEqual(decision.confidence, 0.98)
        self.assertEqual(decision.strategy, "direct")
        self.assertEqual(decision.primary_tool, "check_eligibility")
        self.assertEqual(decision.allowed_tools, ("check_eligibility",))

        rate = QueryRouter(resolver_enabled=False).plan(
            "What rate applies to applicant 1007?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(rate.intent, "loan")
        self.assertEqual(rate.strategy, "direct")

    def test_weighted_english_and_bangla_document_signals(self):
        router = QueryRouter(resolver_enabled=False)
        english = router.plan("What is the processing fee policy?", self.registry, True)
        bangla = router.plan("প্রসেসিং ফি নীতি কী?", self.registry, True)
        self.assertEqual(english.intent, "documents")
        self.assertEqual(bangla.intent, "documents")
        self.assertGreater(english.document_score, 2)
        self.assertGreaterEqual(bangla.document_score, 3)

        general_loan = router.plan(
            "What is the minimum credit score for a Personal Loan?",
            self.registry,
            True,
        )
        self.assertEqual(general_loan.intent, "documents")
        self.assertEqual(general_loan.strategy, "direct")

        income = router.plan(
            "ব্যক্তিগত ঋণের জন্য সর্বনিম্ন মাসিক আয় কত হতে হবে?",
            self.registry,
            True,
        )
        self.assertEqual(income.intent, "documents")

    def test_confidence_threshold_is_configurable(self):
        question = "প্রসেসিং ফি নীতি কী?"
        normal = QueryRouter(confidence_threshold=0.80, resolver_enabled=False).plan(
            question, self.registry, True
        )
        strict = QueryRouter(confidence_threshold=0.90, resolver_enabled=False).plan(
            question, self.registry, True
        )
        self.assertEqual(normal.intent, "documents")
        self.assertEqual(strict.intent, "hybrid")
        self.assertEqual(normal.confidence, strict.confidence)

    def test_database_route_gets_only_read_only_database_tools(self):
        router = QueryRouter(resolver_enabled=False)
        decision = router.plan(
            "How many applications are in the database?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(decision.intent, "database")
        self.assertEqual(decision.strategy, "restricted_agent")
        self.assertEqual(
            decision.allowed_tools,
            ("inspect_databases", "query_database"),
        )
        self.assertEqual(
            router.plan("Show the maximum requested amount.", self.registry, True).intent,
            "database",
        )
        self.assertEqual(
            router.plan("মোট কতটি আবেদন আছে?", self.registry, True).intent,
            "database",
        )

    def test_complete_token_matching_avoids_partial_substrings(self):
        decision = QueryRouter(resolver_enabled=False).plan(
            "What did the policymaker say?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(decision.document_score, 0)

    def test_genuine_multi_source_query_uses_hybrid(self):
        decision = QueryRouter(resolver_enabled=False).plan(
            "Compare application 1007 against the policy limit.",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(decision.intent, "hybrid")
        self.assertEqual(decision.strategy, "full_agent")
        self.assertIn("multiple sources", decision.reason)

    def test_connector_alone_does_not_force_hybrid(self):
        decision = QueryRouter(resolver_enabled=False).plan(
            "Compare the processing fee policy.",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(decision.intent, "documents")

    def test_resolver_corrects_misspelling_then_reroutes_once(self):
        completions = FakeResolverCompletions(
            {
                "interpreted_question": "Is applicant 1007 eligible?",
                "predicted_intent": "Eligibility Check",
                "preserved_terms": ["1007"],
                "summary": "Corrected applicant and eligibility spelling.",
                "confidence": 93,
            }
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        decision = QueryRouter(client=client, model="test-model").plan(
            "Is aplicant 1007 eligble?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(completions.calls, 1)
        self.assertEqual(decision.intent, "loan")
        self.assertTrue(decision.resolver_used)
        self.assertTrue(decision.resolver_accepted)
        self.assertEqual(decision.interpreted_question, "Is applicant 1007 eligible?")
        self.assertEqual(decision.resolver_confidence, 0.93)

    def test_resolver_cannot_change_a_number(self):
        completions = FakeResolverCompletions(
            {
                "interpreted_question": "Is applicant 1008 eligible?",
                "predicted_intent": "loan",
                "preserved_terms": ["1008"],
                "summary": "Changed the application ID.",
                "confidence": 0.99,
            }
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        decision = QueryRouter(client=client, model="test-model").plan(
            "Is aplicant 1007 eligble?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(completions.calls, 1)
        self.assertEqual(decision.intent, "hybrid")
        self.assertTrue(decision.resolver_used)
        self.assertFalse(decision.resolver_accepted)
        self.assertIn("critical fact", decision.reason)

    def test_resolver_cannot_remove_or_replace_a_product_name(self):
        completions = FakeResolverCompletions(
            {
                "interpreted_question": "What is the personal loan policy?",
                "predicted_intent": "documents",
                "preserved_terms": ["personal loan"],
                "summary": "Changed the product.",
                "confidence": 0.99,
            }
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        decision = QueryRouter(client=client, model="test-model").plan(
            "What is the SME lon polcy?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(decision.intent, "hybrid")
        self.assertFalse(decision.resolver_accepted)
        self.assertIn("sme", decision.preserved_terms)

    def test_malformed_resolver_output_fails_safely(self):
        completions = FakeRawResolverCompletions("not json")
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        decision = QueryRouter(client=client, model="test-model").plan(
            "What is the procesing fee polcy?",
            self.registry,
            has_documents=True,
        )
        self.assertEqual(completions.calls, 1)
        self.assertEqual(decision.intent, "hybrid")
        self.assertTrue(decision.resolver_used)
        self.assertFalse(decision.resolver_accepted)
        self.assertIn("failed safely", decision.reason)

    def test_resolver_cannot_replace_a_named_entity(self):
        completions = FakeResolverCompletions(
            {
                "interpreted_question": "Tell me about Karim.",
                "predicted_intent": "database",
                "preserved_terms": ["Karim"],
                "summary": "Changed the applicant name.",
                "confidence": 0.90,
            }
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        decision = QueryRouter(client=client, model="test-model").plan(
            "Tell me abot Rahim.",
            self.registry,
            has_documents=True,
        )
        self.assertFalse(decision.resolver_accepted)
        self.assertIn("rahim", decision.preserved_terms)

    def test_legacy_mode_preserves_old_10xx_limit(self):
        decision = QueryRouter(mode="legacy").plan(
            "Is applicant 9001 eligible?",
            self.registry,
            has_documents=True,
        )
        self.assertNotEqual(decision.intent, "loan")
        self.assertEqual(decision.strategy, "full_agent")


if __name__ == "__main__":
    unittest.main()
