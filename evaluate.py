from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


FACT_GROUPS = {
    "S1": [["650"]],
    "S2": [["2000000", "20 lakh"]],
    "S3": [["11.0%", "11%"]],
    "S4": [["4000"]],
    "S5": [["2%"], ["12 month"], ["no fee"]],
    "S6": [["regional credit committee"]],
    "S7": [["yes"], ["9893"], ["24.8"]],
    "S8": [["9893"]],
    "S9": [["cryptocurrency"], ["no", "cannot", "does not"]],
    "S10": [["30000"]],
    "S11": [],
}


def normalize(value: str) -> str:
    """Normalize Bangla digits and separators without changing meaning."""
    value = value.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")).casefold()
    value = value.replace(",", "")
    return re.sub(r"\s+", " ", value).strip()


def ask(base_url: str, question: str, timeout: int) -> dict[str, Any]:
    """Send one case through the required public HTTP API."""
    body = json.dumps({"question": question}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/ask",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def score_case(case: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Score status, expected source filenames, and important answer facts."""
    case_id = str(case["id"])
    answer = normalize(str(actual.get("answer", "")))
    citations = [str(item) for item in actual.get("citations", [])]
    status_pass = actual.get("status") == case.get("expected_status")
    citation_pass = all(
        any(citation.startswith(expected) for citation in citations)
        for expected in case.get("citations", [])
    )
    if case.get("expected_status") == "not_found":
        citation_pass = citation_pass and not citations
    fact_pass = all(
        any(normalize(option) in answer for option in alternatives)
        for alternatives in FACT_GROUPS[case_id]
    )
    return {
        "id": case_id,
        "question": case["question"],
        "passed": status_pass and citation_pass and fact_pass,
        "status_pass": status_pass,
        "citation_pass": citation_pass,
        "fact_pass": fact_pass,
        "actual": actual,
    }


def llm_judge(cases: list[dict[str, Any]], results: list[dict[str, Any]]) -> Any:
    """Run one batch review after deterministic scoring; never override it."""
    from app.ai_client import create_ai_client
    from app.config import get_settings

    settings = get_settings()
    client = create_ai_client(settings)
    review_data = [
        {
            "id": case["id"],
            "question": case["question"],
            "reference": case["answer"],
            "actual": result["actual"],
        }
        for case, result in zip(cases, results)
    ]
    response = client.chat.completions.create(
        model=settings.chat_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict secondary evaluator. Return only a JSON array. "
                    "For each item return id, pass (boolean), and a short reason. Judge "
                    "semantic correctness and grounding. Do not override deterministic scores."
                ),
            },
            {"role": "user", "content": json.dumps(review_data, ensure_ascii=False)},
        ],
    )
    text = (response.choices[0].message.content or "").strip()
    match = re.search(r"\[[\s\S]*\]", text)
    return json.loads(match.group(0)) if match else {"unparsed": text}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Loan Desk /ask API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", type=Path, default=Path("evaluation_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("evaluation_report.json"))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--llm-judge", action="store_true")
    parser.add_argument(
        "--local-mode", choices=("legacy", "adaptive", "semantic"),
        help="Call the application in-process on an existing evaluation index and collect traces.",
    )
    args = parser.parse_args()
    if args.local_mode:
        os.environ["ROUTER_MODE"] = args.local_mode
        os.environ["AUTO_INGEST"] = "0"
        os.environ["INCLUDE_DEBUG_TRACE"] = "1"
        if args.local_mode == "semantic":
            os.environ["SEMANTIC_STRICT"] = "1"
        from app.main import service, public_response
        if not service.index.size:
            parser.error("Ingest the test documents into a separate CHROMA_PATH before evaluation.")

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = []
    for case in cases:
        started = time.perf_counter()
        if args.local_mode:
            raw = service.answer(case["question"])
            result = score_case(case, public_response(raw).model_dump())
            result["execution"] = {
                key: raw["routing_trace"][key] for key in (
                    "route", "model_call_count", "tool_call_count", "fallback_used", "executed_tools",
                    "resolver_used", "semantic_error",
                )
            }
        else:
            result = score_case(case, ask(args.base_url, case["question"], args.timeout))
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        results.append(result)
        print(f"{result['id']}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    passed = sum(result["passed"] for result in results)
    report: dict[str, Any] = {
        "deterministic": {
            "passed": passed,
            "total": len(results),
            "accuracy": round(passed / len(results), 4) if results else 0,
        },
        "results": results,
    }
    if args.local_mode:
        report["mode"] = args.local_mode
        report["runtime"] = {
            "chat": service.settings.chat_model,
            "embedding": service.settings.embedding_model,
            "chunks": service.index.size,
        }
        if results:
            report["averages"] = {
                key: round(sum(r["execution"][key] for r in results) / len(results), 4)
                for key in ("model_call_count", "tool_call_count", "fallback_used")
            }
    if args.llm_judge:
        report["llm_judge"] = llm_judge(cases, results)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Deterministic accuracy: {passed}/{len(results)}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
