from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    """Read a true-or-false setting from the environment."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: Path) -> Path:
    """Read a folder setting and turn relative paths into full project paths."""
    value = Path(os.getenv(name, str(default))).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


@dataclass(frozen=True)
class Settings:
    # Chat/vision can use the assessment gateway while embeddings use a
    # separate OpenAI-compatible provider such as local Ollama.
    ai_base_url: str = (
        os.getenv("AI_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "http://127.0.0.1:8001/v1"
    ).rstrip("/")
    ai_api_key: str = (
        os.getenv("AI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or "local-key"
    )
    chat_model: str = os.getenv("CHAT_MODEL", "local-chat-model")
    embedding_base_url: str | None = (
        os.getenv("EMBEDDING_BASE_URL", "").rstrip("/") or None
    )
    embedding_api_key: str | None = os.getenv("EMBEDDING_API_KEY") or None
    embedding_model: str = (
        os.getenv("EMBEDDING_MODEL")
        or os.getenv("EMBED_MODEL")
        or "local-embedding-model"
    )
    vision_model: str = os.getenv("VISION_MODEL", "local-vision-model")

    documents_dir: Path = _path("DOCUMENTS_DIR", PROJECT_ROOT / "data" / "documents")
    databases_dir: Path = _path("DATABASES_DIR", PROJECT_ROOT / "data" / "databases")
    chroma_path: Path = _path("CHROMA_PATH", PROJECT_ROOT / "data" / "chroma")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "assessment_documents")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "240"))
    spreadsheet_rows_per_chunk: int = int(os.getenv("SPREADSHEET_ROWS_PER_CHUNK", "1"))
    docx_lines_per_chunk: int = int(os.getenv("DOCX_LINES_PER_CHUNK", "50"))
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    min_vector_similarity: float = float(os.getenv("MIN_VECTOR_SIMILARITY", "0.12"))
    max_tool_rounds: int = int(os.getenv("MAX_TOOL_ROUNDS", "6"))
    max_sql_rows: int = int(os.getenv("MAX_SQL_ROWS", "50"))
    sql_timeout_seconds: float = float(os.getenv("SQL_TIMEOUT_SECONDS", "3"))

    enable_vision: bool = _bool("ENABLE_VISION", True)
    auto_ingest: bool = _bool("AUTO_INGEST", True)
    force_tool_first_turn: bool = _bool("FORCE_TOOL_FIRST_TURN", True)
    include_debug_trace: bool = _bool("INCLUDE_DEBUG_TRACE", True)

    router_mode: str = os.getenv("ROUTER_MODE", "adaptive").strip().lower()
    semantic_strict: bool = _bool("SEMANTIC_STRICT", False)
    router_confidence_threshold: float = float(
        os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.80")
    )
    router_fallback_enabled: bool = _bool("ROUTER_FALLBACK_ENABLED", True)
    router_llm_resolver_enabled: bool = _bool("ROUTER_LLM_RESOLVER_ENABLED", True)


def get_settings() -> Settings:
    """Create and return the application's complete configuration."""
    return Settings()

