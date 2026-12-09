from __future__ import annotations

import importlib
import sys


REQUIRED = ["openai", "fastapi", "uvicorn", "numpy", "pypdf", "dotenv", "chromadb"]


def main() -> int:
    """Check dependencies, configuration, and discovered data before startup."""
    print(f"Python: {sys.version.split()[0]}")
    missing = []
    for package in REQUIRED:
        try:
            importlib.import_module(package)
            print(f"[OK] {package}")
        except ImportError:
            missing.append(package)
            print(f"[MISSING] {package}")
    if missing:
        print("\nInstall dependencies: pip install -r requirements.txt")
        return 1

    from app.config import get_settings
    from app.source_registry import SourceRegistry

    settings = get_settings()
    registry = SourceRegistry(settings.documents_dir, settings.databases_dir)
    registry.refresh()
    print("\nProvider configuration:")
    print(f"  chat base URL:      {settings.ai_base_url}")
    print(f"  chat model:         {settings.chat_model}")
    print(
        "  embedding base URL: "
        f"{settings.embedding_base_url or settings.ai_base_url}"
    )
    print(f"  embedding model:    {settings.embedding_model}")
    print(f"  vision model:       {settings.vision_model}")
    print(f"  Chroma path:     {settings.chroma_path}")
    print(f"  collection:      {settings.chroma_collection}")
    print("Data discovered:")
    print(f"  documents: {len(registry.documents)}")
    print(f"  databases: {len(registry.databases)}")
    placeholders = [
        settings.ai_base_url,
        settings.ai_api_key,
        settings.chat_model,
        settings.embedding_base_url or settings.ai_base_url,
        settings.embedding_api_key or settings.ai_api_key,
        settings.embedding_model,
        settings.vision_model,
    ]
    if any(value.startswith(("local-", "replace-with-")) for value in placeholders):
        print(
            "\n[WARNING] Copy .env.ollama.example or .env.gateway.example to .env "
            "and enter any required provider values."
        )
        return 2
    print("\nPreflight passed. Start with: uvicorn app.main:app --host 0.0.0.0 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

