from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from app.ai_client import create_ai_client
from app.config import get_settings
from app.router import QueryRouter
from app.source_registry import SourceRegistry


ROUTES = ("conversation", "loan", "documents", "database", "hybrid")
CALIBRATION_THRESHOLDS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def macro_f1(expected: list[str], actual: list[str]) -> float:
    """Return the unweighted mean F1 across the five route labels."""
    scores = []
    for route in ROUTES:
        true_positive = sum(e == route and a == route for e, a in zip(expected, actual))
        false_positive = sum(e != route and a == route for e, a in zip(expected, actual))
        false_negative = sum(e == route and a != route for e, a in zip(expected, actual))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append((2 * true_positive / denominator) if denominator else 0.0)
    return round(sum(scores) / len(scores), 4)


def evaluate(
    cases: list[dict[str, Any]],
    *,
    registry: SourceRegistry,
    client: Any,
    model: str,
    mode: str,
    threshold: float,
    resolver_enabled: bool,
) -> dict[str, Any]:
    """Evaluate one router mode and retain its explainable decisions."""
    router = QueryRouter(
        client=client,
        model=model,
        mode=mode,
        confidence_threshold=threshold,
        resolver_enabled=resolver_enabled,
    )
    details = []
    total_ms = 0.0
    for case in cases:
        started = time.perf_counter()
        decision = router.plan(
            str(case["question"]),
            registry,
            has_documents=bool(registry.documents),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        total_ms += elapsed_ms
        details.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected": case["expected_route"],
                "actual": decision.intent,
                "correct": decision.intent == case["expected_route"],
                "confidence": decision.confidence,
                "strategy": decision.strategy,
                "resolver_used": decision.resolver_used,
                "resolver_accepted": decision.resolver_accepted,
                "elapsed_ms": round(elapsed_ms, 2),
                "reason": decision.reason,
            }
        )

    expected = [item["expected"] for item in details]
    actual = [item["actual"] for item in details]
    correct = sum(item["correct"] for item in details)
    wrong_high_confidence = sum(
        not item["correct"] and item["confidence"] >= threshold for item in details
    )
    return {
        "mode": mode,
        "threshold": threshold,
        "cases": len(details),
        "correct": correct,
        "accuracy": round(correct / len(details), 4) if details else 0.0,
        "macro_f1": macro_f1(expected, actual),
        "wrong_high_confidence": wrong_high_confidence,
        "resolver_calls": sum(item["resolver_used"] for item in details),
        "resolver_accepts": sum(item["resolver_accepted"] for item in details),
        "average_latency_ms": round(total_ms / len(details), 2) if details else 0.0,
        "details": details,
    }


def calibration_key(report: dict[str, Any]) -> tuple[Any, ...]:
    """Prefer safety, accuracy, fewer model calls, then a stable tie near 0.80."""
    return (
        report["wrong_high_confidence"],
        report["accuracy"] < 0.90,
        -report["accuracy"],
        report["resolver_calls"],
        round(report["average_latency_ms"] / 10),
        abs(report["threshold"] - 0.80),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare legacy and adaptive routing.")
    parser.add_argument("--cases", type=Path, default=Path("routing_evaluation_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("routing_evaluation_report.json"))
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--no-resolver", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    registry = SourceRegistry(settings.documents_dir, settings.databases_dir)
    registry.refresh()
    client = None if args.no_resolver else create_ai_client(settings)
    resolver_enabled = not args.no_resolver
    threshold = args.threshold if args.threshold is not None else settings.router_confidence_threshold

    if args.calibrate:
        calibration_cases = [item for item in cases if item["split"] == "calibration"]
        heldout_cases = [item for item in cases if item["split"] == "heldout"]
        candidates = [
            evaluate(
                calibration_cases,
                registry=registry,
                client=client,
                model=settings.chat_model,
                mode="adaptive",
                threshold=value,
                resolver_enabled=resolver_enabled,
            )
            for value in CALIBRATION_THRESHOLDS
        ]
        selected = min(candidates, key=calibration_key)
        report = {
            "calibration": candidates,
            "selected_threshold": selected["threshold"],
            "heldout": evaluate(
                heldout_cases,
                registry=registry,
                client=client,
                model=settings.chat_model,
                mode="adaptive",
                threshold=selected["threshold"],
                resolver_enabled=resolver_enabled,
            ),
        }
    else:
        report = {
            "legacy": evaluate(
                cases,
                registry=registry,
                client=None,
                model=settings.chat_model,
                mode="legacy",
                threshold=threshold,
                resolver_enabled=False,
            ),
            "adaptive": evaluate(
                cases,
                registry=registry,
                client=client,
                model=settings.chat_model,
                mode="adaptive",
                threshold=threshold,
                resolver_enabled=resolver_enabled,
            ),
        }

    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Router report: {args.output}")


if __name__ == "__main__":
    main()
