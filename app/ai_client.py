from __future__ import annotations

from openai import OpenAI

from app.config import Settings


def _create_client(base_url: str, api_key: str) -> OpenAI:
    """Create one OpenAI-compatible client without coupling provider roles."""
    return OpenAI(
        api_key=api_key or "local-key",
        base_url=base_url.rstrip("/"),
    )


def create_ai_client(settings: Settings) -> OpenAI:
    """Create the chat and vision client."""
    return _create_client(settings.ai_base_url, settings.ai_api_key)


def create_embedding_client(settings: Settings) -> OpenAI:
    """Create the embedding client, falling back to the chat provider."""
    return _create_client(
        settings.embedding_base_url or settings.ai_base_url,
        settings.embedding_api_key or settings.ai_api_key,
    )

