from __future__ import annotations

from app.ai_client import create_ai_client, create_embedding_client
from app.config import get_settings


def main() -> int:
    """Check that the configured embedding and chat endpoints really work."""
    settings = get_settings()
    client = create_ai_client(settings)
    embedding_client = create_embedding_client(settings)

    print("Checking embedding endpoint...")
    embedding = embedding_client.embeddings.create(
        model=settings.embedding_model,
        input=["OpenAI-compatible embedding check"],
    )
    dimensions = len(embedding.data[0].embedding)
    print(f"[OK] Embedding model returned {dimensions} dimensions")

    print("Checking chat + function calling...")
    response = client.chat.completions.create(
        model=settings.chat_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "Call the echo tool once with value='working'. Do not answer directly.",
            },
            {"role": "user", "content": "Test function calling."},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo a test value.",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        tool_choice="required",
    )
    tool_calls = response.choices[0].message.tool_calls or []
    if not tool_calls:
        raise RuntimeError("Chat endpoint responded, but did not return an OpenAI-compatible tool call.")
    print(f"[OK] Chat model called: {tool_calls[0].function.name}")
    print("\nProvider compatibility passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

