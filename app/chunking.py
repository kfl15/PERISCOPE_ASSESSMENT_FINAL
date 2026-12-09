from __future__ import annotations

import hashlib
import re

from app.models import Chunk, LoadedSection


_BOUNDARY_RE = re.compile(r"\n\s*\n|(?<=[.!?])\s+|\n")


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split long text near sentence boundaries and keep the requested overlap."""
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        hard_end = min(len(text), start + chunk_size)
        end = hard_end
        if hard_end < len(text):
            window = text[start:hard_end]
            boundaries = [match.end() for match in _BOUNDARY_RE.finditer(window)]
            useful = [pos for pos in boundaries if pos >= int(chunk_size * 0.55)]
            if useful:
                end = start + useful[-1]

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def chunk_sections(
    sections: list[LoadedSection],
    *,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    """Turn loaded sections into final chunks with stable IDs and source metadata."""
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    output: list[Chunk] = []
    for section in sections:
        # Structured loaders can declare an atomic unit, such as one spreadsheet
        # row or a configured block of DOCX lines. Do not split that unit again.
        if section.metadata.get("preserve_as_chunk"):
            pieces = [section.text.strip()] if section.text.strip() else []
        else:
            pieces = _split_text(section.text, chunk_size, overlap)
        for index, piece in enumerate(pieces, start=1):
            location = section.location
            if len(pieces) > 1:
                location = f"{location}/chunk-{index}" if location else f"chunk-{index}"
            raw_id = f"{section.source_name}|{location}|{index}|{piece[:80]}"
            chunk_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:16]
            output.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source_name=section.source_name,
                    location=location,
                    metadata=dict(section.metadata),
                )
            )
    return output

