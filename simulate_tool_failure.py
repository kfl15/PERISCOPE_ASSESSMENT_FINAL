"""Reproduce the design note's controlled, offline tool-selection example.

The fake model always responds without choosing a tool. This is a simulation,
not a live-model benchmark or a claim that the legacy agent always fails.
"""

from pathlib import Path
from types import SimpleNamespace

from app.agent import AssessmentAgent
from app.config import Settings
from app.source_registry import SourceRegistry


class FakeModelWithoutToolCalls:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **_kwargs: object) -> SimpleNamespace:
        self.calls += 1
        message = SimpleNamespace(
            content="I don't know based on the provided sources.",
            tool_calls=[],
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def main() -> None:
    project = Path(__file__).resolve().parent
    registry = SourceRegistry(project / "data/documents", project / "data/databases")
    registry.refresh()
    question = "What is the monthly EMI for applicant 1007?"
    print(f"Controlled simulation, no live model: {question}")

    for mode in ("legacy", "adaptive"):
        fake = FakeModelWithoutToolCalls()
        client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
        agent = AssessmentAgent(
            client=client,
            settings=Settings(
                router_mode=mode,
                router_llm_resolver_enabled=False,
                force_tool_first_turn=True,
            ),
            registry=registry,
            # No document search is used in this controlled scenario.
            index=SimpleNamespace(size=1),
            embed_many=lambda _texts: [],
        )
        result = agent.answer(question)
        print(f"{mode}: {result['status']}; model calls: {fake.calls}")
        print(f"  {result['answer']}")


if __name__ == "__main__":
    main()
