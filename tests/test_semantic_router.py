import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.agent import AssessmentAgent
from app.config import Settings
from app.intent_examples import INTENT_EXAMPLES
from app.models import Chunk, RouteDecision, RoutingEvidence
from app.query_planner import choose_plan
from app.router import QueryRouter
from app.semantic_router import SemanticRouter
from app.service import AssistantService
from app.source_registry import DatabaseSource, SourceRegistry
from app.vector_store import ChromaHybridIndex


CASES = json.loads((Path(__file__).parent / "fixtures/semantic_regressions.json").read_text())


def registry():
    sources = SourceRegistry(Path("docs"), Path("databases"))
    sources.documents = [Path("D03_SME_Growth_Loan_Product_Sheet.md")]
    sources.databases = {"loans": DatabaseSource("loans", Path("loans.db"), {
        "applications": [{"name": key, "type": "INTEGER"}
                         for key in ("requested_amount", "business_years", "monthly_income")]
    })}
    return sources


def evidence(question, **scores):
    similarities = dict.fromkeys(INTENT_EXAMPLES, 0.1)
    similarities.update(scores)
    return RoutingEvidence(question, 5, similarities=similarities,
                           schema_similarity=0.6, passage_similarity=0.52)


def chat_reply(text):
    client = Mock()
    message = Mock(content=text, tool_calls=[])
    client.chat.completions.create.return_value = Mock(choices=[Mock(message=message)])
    return client


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.sources = registry()
        self.router = QueryRouter(mode="semantic")

    def plan(self, question, **scores):
        return self.router.plan(question, self.sources, True, evidence=evidence(question, **scores))

    def test_regressions_with_fixed_observations(self):
        # Rounded observations from local Qwen. Live checks use evaluate_router.py --semantic.
        scores = [(0.66, 0.50, 0.74, 0.56), (0.70, 0.54, 0.53, 0.64), (0.63, 0.63, 0.45, 0.73)]
        for case, (docs, db, passage, schema) in zip(CASES, scores):
            q = case["question"]
            data = evidence(q, documents=docs, database=db)
            data.passage_similarity, data.schema_similarity = passage, schema
            route = self.router.plan(q, self.sources, True, evidence=data)
            self.assertEqual(route.intent, case["expected_route"])
            self.assertIn(case["expected_tool"], route.allowed_tools)
        v2 = QueryRouter(resolver_enabled=False).plan(CASES[1]["question"], self.sources, True)
        self.assertEqual(v2.intent, "database")

    def test_bangla_id_and_invalid_numbers(self):
        route = self.plan("১০০৭ নম্বর আবেদনকারী কি ঋণ পাবেন?", loan=.91)
        self.assertEqual((route.application_id, route.intent), (1007, "loan"))
        for q in ("application 2026-11-01", "BDT 1007", "applicant 3,000", "app 500 BDT"):
            self.assertIsNone(self.plan(q, loan=.9).application_id)

    def test_mixed_query_requires_both_sources(self):
        route = self.plan("Is applicant 1007 eligible according to credit policy?", loan=.9)
        self.assertEqual(set(route.required_tools), {"check_eligibility", "search_documents"})
        self.assertNotIn("query_database", route.allowed_tools)
        result = dict(status="answered", citations=["rules.md#1"], answer="Yes [rules.md#1]",
                      evidence=[dict(type="document_chunk", citation="rules.md#1")])
        AssessmentAgent._validate_sources(result, route)
        self.assertEqual(result["status"], "not_found")

    def test_reject_forged_citation(self):
        result = dict(status="answered", citations=["rules.md#1"], answer="Yes [rules.md#2]",
                      evidence=[dict(type="document_chunk", citation="rules.md#1")])
        AssessmentAgent._validate_sources(result, RouteDecision("documents", "test"))
        self.assertEqual(result["citations"], [])

    def test_invalid_or_unavailable_plans(self):
        for text in ('{"intent":"database"}', '{"intent":"loan","app_id":234}', "invalid"):
            with self.assertRaises(ValueError):
                choose_plan(chat_reply(text), "test", "Hi", {"loan"})

    def test_near_tie_calls_planner_once_and_preserves_question(self):
        client = chat_reply('{"intent":"documents"}')
        self.router = QueryRouter(mode="semantic", client=client, model="test")
        route = self.plan("Could I borrow 20000?", documents=.6, database=.6)
        self.assertTrue(route.resolver_accepted)
        self.assertEqual(route.intent, "documents")
        self.assertIsNone(route.interpreted_question)
        client.chat.completions.create.assert_called_once()

    def test_disabled_planner_and_missing_source(self):
        self.assertEqual(self.plan("uncertain", documents=.6, database=.6).allowed_tools, ())
        q = "Loan conditions"
        route = self.router.plan(q, self.sources, False, evidence=evidence(q, documents=.95))
        self.assertEqual(route.intent, "clarify")
        with self.assertRaises(ValueError):
            self.router.plan("different", self.sources, True, evidence=evidence(q))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index = ChromaHybridIndex(self.root / "idx", embedding_model="test")
        self.sources = registry()
        self.calls = []
        self.index.build([Chunk("a", "working capital", "product.md", "1")], self.embed)
        self.semantic = SemanticRouter(self.index, self.embed, "test", strict=True)

    def embed(self, texts):
        self.calls.append(texts)
        return [[1.0, 0.0] if t in INTENT_EXAMPLES["documents"] or
                t in {"working capital", "grow my shop"} else [0.0, 1.0] for t in texts]

    def test_dense_only_and_request_cache(self):
        agent = AssessmentAgent(client=chat_reply("Finance [product.md#1]"),
                                settings=Settings(router_mode="semantic"), registry=self.sources,
                                index=self.index, embed_many=self.embed, semantic=self.semantic)
        result = agent.answer("grow my shop")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["evidence"][0]["lexical_score"], 0)
        self.assertAlmostEqual(result["evidence"][0]["retrieval_score"], 1/61, places=6)
        self.assertEqual(self.calls.count(["grow my shop"]), 1)
        self.assertEqual(result["routing_trace"]["executed_tools"], ["search_documents"])

    def test_reference_cache_and_schema_change(self):
        self.semantic.collect("grow my shop", self.sources, 1)
        self.calls.clear()
        self.semantic.collect("grow my shop", self.sources, 1)
        self.assertEqual(self.calls, [["grow my shop"]])
        self.sources.databases.clear()
        e = self.semantic.collect("grow my shop", self.sources, 1)
        self.assertIsNone(e.schema_match)
        self.assertGreater(len(self.calls), 2)

    def test_strict_failure_and_recovery(self):
        self.semantic.embed = Mock(return_value=[[float("nan")]])
        with self.assertRaises(RuntimeError):
            self.semantic.collect("q", self.sources, 1)
        self.semantic.strict = False
        self.assertTrue(self.semantic.collect("q", self.sources, 1).error)
        self.semantic.embed = self.embed
        self.assertIsNone(self.semantic.collect("q", self.sources, 1).error)
        self.assertEqual(self.semantic.last_status, "hybrid")

    def test_model_change_blocks_dense_search(self):
        other = ChromaHybridIndex(self.root / "idx", embedding_model="other")
        self.assertFalse(other.dense_available)
        self.assertEqual(other.search("capital", self.embed)[0].vector_score, -1)

    def test_strict_ingestion_and_health(self):
        settings = Settings(router_mode="semantic", semantic_strict=True,
                            documents_dir=self.root / "docs", databases_dir=self.root / "db",
                            chroma_path=self.root / "service", embedding_model="test", enable_vision=False)
        service = AssistantService(settings)
        (settings.documents_dir / "x.txt").write_text("working capital")
        service.embed_many = Mock(side_effect=RuntimeError("private message"))
        with self.assertRaises(RuntimeError):
            service.ingest()
        self.assertEqual(service.health()["status"], "degraded")
        self.assertNotIn("private message", str(service.health()))
        service.embed_many = self.embed
        service.ingest()
        self.assertEqual(service.health()["status"], "ready")

    def test_deterministic_lexical_ties_and_empty_index(self):
        self.index.clear()
        self.assertEqual(self.index.search("missing", self.embed), [])
        self.index.build_lexical([Chunk(k, "term", "a.md", k) for k in ("b", "a")])
        hits = self.index.search("term", self.embed)
        self.assertEqual([h.chunk.chunk_id for h in hits], ["b", "a"])
        self.assertAlmostEqual(hits[0].score, 1 / 61, places=6)

    def test_cached_chunk_id_and_scalar_citation_validation(self):
        agent = AssessmentAgent(client=chat_reply("Finance [a]"),
                                settings=Settings(router_mode="semantic"), registry=self.sources,
                                index=self.index, embed_many=self.embed, semantic=self.semantic)
        result = agent.answer("grow my shop")
        self.assertEqual(result["citations"], ["product.md#1"])
        self.assertIn("[product.md#1]", result["answer"])
        route = RouteDecision("database", "test")
        for answer, status in [("Total is 50.", "answered"), ("Total is 60.", "not_found")]:
            result = agent._final_result(
                question="count", answer=answer, citations=["db:source"],
                evidence=[{"type": "database_rows", "rows": [{"count": 50}],
                           "citation": "db:source"}], route=route, trace=[]
            )
            agent._validate_sources(result, route)
            self.assertEqual(result["status"], status)

    def test_degraded_search_is_visible_without_provider_message(self):
        self.index.build_lexical([Chunk("a", "working capital", "product.md", "1")],
                                 error="sensitive detail")
        self.semantic.strict = False
        e = self.semantic.collect("working capital", self.sources, 1)
        self.assertTrue(e.error)
        self.assertEqual(e.hits[0].vector_score, -1)
        self.assertNotIn("sensitive detail", str(self.index.storage_info))
        self.assertEqual(self.semantic.last_status, "degraded")
        self.semantic.strict = True
        with self.assertRaises(RuntimeError):
            self.semantic.collect("working capital", self.sources, 1)

    def test_untagged_index_requires_rebuild_in_strict_mode(self):
        legacy = ChromaHybridIndex(self.root / "legacy")
        legacy.build([Chunk("abc", "working capital", "rules.md", "a")], self.embed)
        strict = SemanticRouter(legacy, self.embed, "test", strict=True)
        with self.assertRaises(RuntimeError):
            strict.collect("grow my shop", self.sources, 1)

    def test_zero_vector_is_rejected(self):
        def zeros(texts):
            return [[0.0, 0.0] for _ in texts]
        with self.assertRaises(RuntimeError):
            self.index.build([Chunk("b", "another", "terms.md", "2")], zeros)
        self.assertEqual(self.index.chunks[0].chunk_id, "a")
        hits = self.index.search("working capital", zeros)
        self.assertTrue(self.index.last_dense_error)
        self.assertEqual(hits[0].vector_score, -1)

    def test_legacy_modes_make_no_routing_embeddings(self):
        for mode in ("legacy", "adaptive"):
            self.calls.clear()
            agent = AssessmentAgent(
                client=chat_reply("Hello"), settings=Settings(router_mode=mode),
                registry=self.sources, index=self.index, embed_many=self.embed,
            )
            self.assertEqual(agent.answer("Hello")["route"]["intent"], "conversation")
            self.assertEqual(self.calls, [])
