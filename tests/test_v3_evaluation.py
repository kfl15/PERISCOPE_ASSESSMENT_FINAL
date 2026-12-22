import json
import unittest
from collections import Counter
from pathlib import Path

from app.intent_examples import INTENT_EXAMPLES
from evaluate_router import macro_f1, summarize_cases


class EvaluationTests(unittest.TestCase):
    def test_challenge_is_separate_from_reference_utterances(self):
        root = Path(__file__).resolve().parents[1]
        fixture = root / "tests" / "fixtures"
        cases = json.loads((fixture / "semantic_challenge.json").read_text())
        self.assertEqual(Counter(case["category"] for case in cases), {
            "english": 25, "bangla": 25, "banglish": 25, "indirect": 25, "paraphrase": 30,
            "mixed": 20, "misleading": 20, "typos": 15, "ambiguous": 15,
        })
        self.assertEqual(len({case["id"] for case in cases}), 200)
        questions = {case["question"].casefold() for case in cases}
        self.assertEqual(len(questions), 200)
        references = {q.casefold() for group in INTENT_EXAMPLES.values() for q in group}
        for path in (root / "routing_evaluation_cases.json", root / "evaluation_cases.json",
                     fixture / "semantic_regressions.json"):
            references.update(case["question"].casefold() for case in json.loads(path.read_text()))
        self.assertFalse(questions & references)

    def test_recall_and_abstention_are_separate_from_routing(self):
        cases = [{"category": "mixed", "family": "A", "evidence": "db+D07"},
                 {"category": "mixed", "family": "A", "evidence": "db+D07"},
                 {"category": "ambiguous", "family": "unknown", "evidence": "none"}]
        rows = [
            dict(expected="hybrid", actual="loan", elapsed_ms=10, correct=False,
                 retrieved_sources=["D07_Guarantees#1"]),
            dict(expected="hybrid", actual="hybrid", elapsed_ms=20, correct=True,
                 retrieved_sources=[]),
            dict(expected="clarify", actual="clarify", elapsed_ms=40, correct=True,
                 retrieved_sources=[]),
        ]
        report = summarize_cases(cases, rows)
        self.assertEqual(report["document_recall_at_5"], 0.5)
        self.assertEqual(report["answerable"], {"correct": 1, "total": 2})
        self.assertEqual(report["p95_ms"], 40)
        self.assertEqual(report["consistent_families"], 0)
        self.assertEqual(macro_f1(["clarify", "loan"], ["clarify", "loan"]), 1)
