from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.models import AskRequest, AskResponse
from app.service import AssistantService


settings = get_settings()
service = AssistantService(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ingest the available files automatically when the API starts."""
    if settings.auto_ingest:
        try:
            service.ingest()
        except Exception as exc:
            # Keep the API alive so /health explains configuration/provider errors.
            service.last_ingestion_error = str(exc)
    yield


app = FastAPI(
    title="Loan Desk Assistant",
    version="1.0.0",
    lifespan=lifespan,
)


NOT_FOUND_ANSWERS = {
    "i don't know based on the provided sources.",
    "i don't know based on the provided sources",
}


def public_response(result: dict[str, Any]) -> AskResponse:
    """Reduce the internal agent result to the assessment's exact API contract."""
    answer = str(result.get("answer") or "").strip()
    is_not_found = (
        not answer
        or result.get("status") == "not_found"
        or any(marker in answer.casefold() for marker in NOT_FOUND_ANSWERS)
    )
    if not answer:
        answer = "I don't know based on the provided sources."
    citations = [str(value).split("#", 1)[0] for value in result.get("citations") or []]
    return AskResponse(
        answer=answer,
        citations=[] if is_not_found else list(dict.fromkeys(citations)),
        status="not_found" if is_not_found else "answered",
    )


@app.get("/health")
def health() -> dict:
    """Show whether the service, models, sources, and index are ready."""
    return service.health()


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer one question using the supplied documents and database."""
    try:
        return public_response(service.answer(request.question))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to answer the question.") from exc
