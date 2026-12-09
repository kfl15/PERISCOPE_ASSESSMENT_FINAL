from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


@dataclass(frozen=True)
class OCRLine:
    text: str
    confidence: float
    left: float
    top: float
    right: float
    bottom: float

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2


_CORRECTIONS = {
    "afer": "after",
    "imterest": "interest",
    "instmuction": "instruction",
    "rerum": "return",
    "rerurn": "return",
    "rrerun": "return",
    "returm": "return",
    "tecorded": "recorded",
}


def clean_ocr_text(text: str) -> str:
    """Normalize spacing and a few repeatable character confusions from the scan."""
    text = re.sub(r"\s+", " ", text).strip(" |:·")
    for wrong, right in _CORRECTIONS.items():
        text = re.sub(rf"\b{wrong}\b", right, text, flags=re.IGNORECASE)
    text = re.sub(r"\b[gG9][oO]\s+days\b", "90 days", text)
    text = re.sub(r"\bBD[rR]\b", "BDT", text)
    return text


class LocalOCR:
    """Lightweight local OCR with conservative preprocessing for scanned pages."""

    def __init__(self) -> None:
        self.engine = RapidOCR()

    @staticmethod
    def preprocess(data: bytes) -> np.ndarray:
        """Upscale, lightly denoise, and binarize without erasing thin characters."""
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("OCR image could not be decoded.")
        image = cv2.resize(image, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        image = cv2.GaussianBlur(image, (3, 3), 0)
        return cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    def extract_lines(self, data: bytes) -> list[OCRLine]:
        """Return ordered text lines with their coordinates and confidence."""
        result, _timings = self.engine(self.preprocess(data))
        lines: list[OCRLine] = []
        for item in result or []:
            box, raw_text, confidence = item
            text = clean_ocr_text(str(raw_text))
            if not text or float(confidence) < 0.60:
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            lines.append(
                OCRLine(
                    text=text,
                    confidence=float(confidence),
                    left=min(xs),
                    top=min(ys),
                    right=max(xs),
                    bottom=max(ys),
                )
            )
        return sorted(lines, key=lambda line: (line.top, line.left))


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "item"


def penalty_schedule_rows(lines: list[OCRLine]) -> list[dict[str, Any]]:
    """Pair each left-column table item with its wrapped right-column charge text."""
    item_patterns = (
        "grace period",
        "late payment fee",
        "penal interest",
        "classification",
        "cheque / standing instruction return",
        "cheque/standing instruction return",
    )
    item_lines = [
        line
        for line in lines
        if any(pattern in line.text.casefold() for pattern in item_patterns)
    ]
    item_lines.sort(key=lambda line: line.center_y)
    if len(item_lines) < 5:
        return []

    # The first column ends well before the midpoint of this two-column table.
    table_midpoint = max(line.right for line in item_lines) + 100
    boundaries: list[tuple[float, float]] = []
    for index, line in enumerate(item_lines):
        lower = (
            (item_lines[index - 1].center_y + line.center_y) / 2
            if index
            else line.top - 80
        )
        upper = (
            (line.center_y + item_lines[index + 1].center_y) / 2
            if index + 1 < len(item_lines)
            else line.bottom + 100
        )
        boundaries.append((lower, upper))

    rows: list[dict[str, Any]] = []
    for item_line, (lower, upper) in zip(item_lines, boundaries):
        charge_lines = [
            line
            for line in lines
            if line.left > table_midpoint
            and lower <= line.center_y < upper
            and line is not item_line
            and line.text.casefold() not in {"item", "charge"}
        ]
        charge_lines.sort(key=lambda line: (line.top, line.left))
        charge = clean_ocr_text(" ".join(line.text for line in charge_lines))
        if charge:
            rows.append(
                {
                    "item": clean_ocr_text(item_line.text),
                    "charge": charge,
                    "location": f"row-{_slug(item_line.text)}",
                    "confidence": round(
                        min([item_line.confidence, *[line.confidence for line in charge_lines]]),
                        3,
                    ),
                }
            )
    return rows


def extract_scanned_page(data: bytes) -> dict[str, Any]:
    """Extract a scanned page, preserving the known table's row relationships."""
    lines = LocalOCR().extract_lines(data)
    rows = penalty_schedule_rows(lines)
    line_texts = [line.text for line in lines]
    title = next((text for text in line_texts if "penalty schedule" in text.casefold()), "")
    document_id = next((text for text in line_texts if "document id" in text.casefold()), "")
    footer = next((text for text in line_texts if "waivers require" in text.casefold()), "")
    return {
        "title": title,
        "document_id": document_id,
        "rows": rows,
        "footer": footer,
        "lines": line_texts,
    }
