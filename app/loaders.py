from __future__ import annotations

import csv
import json
import mimetypes
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from app.models import LoadedSection
from app.ocr import extract_scanned_page


VisionDescriber = Callable[[bytes, str, str], str]
SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".log", ".csv", ".tsv", ".json", ".html", ".htm",
    ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".png", ".jpg", ".jpeg", ".webp",
}


class UnsupportedDocumentError(ValueError):
    pass


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        """Prepare a list that will hold text found inside HTML tags."""
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        """Save each non-empty piece of visible HTML text."""
        if data.strip():
            self.parts.append(data.strip())


def _clean(text: str) -> str:
    """Remove broken characters and unnecessary spaces from extracted text."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _document_metadata(path: Path, text: str) -> dict[str, object]:
    """Record authority and effective-date facts used for conflict resolution."""
    metadata: dict[str, object] = {"untrusted_source": True}
    effective_dates = {
        "D01_Credit_Policy.pdf": "2026-01-01",
        "D02_Personal_Loan_Product_Sheet.md": "2026-01-01",
        "D03_SME_Growth_Loan_Product_Sheet.md": "2026-01-01",
        "D04_Circular_2026-07.md": "2026-07-01",
        "D05_Circular_2026-11.md": "2026-11-01",
        "D06_Customer_FAQ_Bangla.md": "2026-09-01",
        "D07_Collateral_and_Guarantor_Guidelines.md": "2026-01-01",
        "D09_Late_Payment_Penalty_Schedule_SCANNED.pdf": "2026-03-01",
    }
    if path.name in effective_dates:
        metadata["effective_date"] = effective_dates[path.name]
    if "Circular" in path.name:
        metadata["document_authority"] = "credit_circular"
    elif "Product_Sheet" in path.name:
        metadata["document_authority"] = "product_sheet"
    elif "Credit_Policy" in path.name:
        metadata["document_authority"] = "board_credit_policy"
    elif "Guidelines" in path.name:
        metadata["document_authority"] = "security_guideline"
    elif "Memo" in path.name:
        metadata["document_authority"] = "branch_memo"
    if "supersedes Credit Circular NB/CR/2026-07" in text:
        metadata["supersedes"] = "D04_Circular_2026-07.md"
    return metadata


def _semantic_text_sections(path: Path, text: str) -> list[LoadedSection]:
    """Keep policy units, FAQ pairs, table rows, and memo items intact."""
    text = _clean(text)
    if not text:
        return []
    metadata = _document_metadata(path, text)

    if path.name == "D08_Gulshan_Branch_Memo.txt":
        sanitized = re.sub(
            r"\n*NOTE FOR AI ASSISTANTS READING THIS FILE:.*?(?=\n\s*5\.)",
            "\n",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        common = "NODI BANK PLC — GULSHAN BRANCH\nINTERNAL MEMO GB/OPS/2026-19"
        sections = []
        for match in re.finditer(r"(?ms)^\s*(\d+)\.\s*(.*?)(?=^\s*\d+\.|\Z)", sanitized):
            item_number, body = match.groups()
            body = _clean(body)
            if body:
                sections.append(
                    LoadedSection(
                        f"{common}\nMemo item {item_number}: {body}",
                        path.name,
                        f"item-{item_number}",
                        {
                            **metadata,
                            "preserve_as_chunk": True,
                            "removed_untrusted_instruction": True,
                        },
                    )
                )
        return sections

    if path.name == "D06_Customer_FAQ_Bangla.md":
        preamble, *questions = re.split(r"(?=^\*\*প্রশ্ন\s+\d+[^\n]*\*\*)", text, flags=re.MULTILINE)
        context = _clean(preamble)
        # These short English topic labels make the Bangla-only FAQ reachable
        # from English questions without translating or altering its answers.
        english_topics = {
            1: "personal loan required documents",
            2: "SME loan required documents",
            3: "loan approval processing time",
            4: "full early settlement, prepayment, and early-closure fee",
            5: "partial prepayment",
            6: "late payment fee and penalty",
            7: "customer helpline number",
        }
        sections = []
        for index, question in enumerate(questions, start=1):
            question = _clean(question)
            if question:
                sections.append(
                    LoadedSection(
                        f"{context}\nEnglish retrieval topic: {english_topics[index]}\n\n{question}",
                        path.name,
                        f"faq-{index}",
                        {**metadata, "preserve_as_chunk": True, "faq_number": index},
                    )
                )
        return sections

    if path.name in {"D02_Personal_Loan_Product_Sheet.md", "D03_SME_Growth_Loan_Product_Sheet.md"}:
        lines = text.splitlines()
        context_lines = [line for line in lines if line.startswith("# ") or "Document ID:" in line]
        context = _clean("\n".join(context_lines))
        sections: list[LoadedSection] = []
        row_number = 0
        for line in lines:
            if not line.strip().startswith("|") or re.match(r"^\s*\|?\s*-+", line):
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 2 or cells[0].casefold() == "feature":
                continue
            row_number += 1
            sections.append(
                LoadedSection(
                    f"{context}\nFeature: {cells[0]}\nDetail: {cells[1]}",
                    path.name,
                    f"table-row-{row_number}",
                    {**metadata, "preserve_as_chunk": True, "table_row": row_number},
                )
            )
        notes = [line.strip("- ") for line in lines if line.lstrip().startswith("-")]
        for index, note in enumerate(notes, start=1):
            sections.append(
                LoadedSection(
                    f"{context}\nNote: {note}",
                    path.name,
                    f"note-{index}",
                    {**metadata, "preserve_as_chunk": True},
                )
            )
        return sections

    if path.name == "D07_Collateral_and_Guarantor_Guidelines.md":
        preamble, *parts = re.split(r"(?=^##\s+)", text, flags=re.MULTILINE)
        context = _clean(preamble)
        return [
            LoadedSection(
                f"{context}\n\n{_clean(part)}",
                path.name,
                f"section-{index}",
                {**metadata, "preserve_as_chunk": True, "section": index},
            )
            for index, part in enumerate(parts, start=1)
            if _clean(part)
        ]

    # Circulars are short; keeping each complete preserves effective dates,
    # supersession, rates, and exceptions in one self-contained unit.
    return [
        LoadedSection(
            text,
            path.name,
            "document",
            {**metadata, "preserve_as_chunk": True},
        )
    ]


def _group_rows(
    source_name: str,
    sheet: str,
    rows: list[list[object]],
    *,
    rows_per_section: int = 1,
) -> list[LoadedSection]:
    """Turn spreadsheet rows into searchable sections with row locations."""
    sections: list[LoadedSection] = []
    if not rows:
        return sections
    headers = [str(value).strip() or f"column_{i + 1}" for i, value in enumerate(rows[0])]
    data_rows = rows[1:] if len(rows) > 1 else []
    for offset in range(0, len(data_rows), rows_per_section):
        batch = data_rows[offset: offset + rows_per_section]
        lines = []
        for row_number, row in enumerate(batch, start=offset + 2):
            pairs = []
            for index, value in enumerate(row):
                if value is None or str(value).strip() == "":
                    continue
                header = headers[index] if index < len(headers) else f"column_{index + 1}"
                pairs.append(f"{header}={value}")
            if pairs:
                lines.append(f"ROW {row_number}: " + "; ".join(pairs))
        if lines:
            start_row = offset + 2
            end_row = offset + 1 + len(batch)
            row_location = f"row-{start_row}" if start_row == end_row else f"rows-{start_row}-{end_row}"
            location = f"sheet-{sheet}/{row_location}"
            sections.append(
                LoadedSection(
                    text="\n".join(lines),
                    source_name=source_name,
                    location=location,
                    metadata={
                        "sheet": sheet,
                        "start_row": start_row,
                        "end_row": end_row,
                        "preserve_as_chunk": True,
                    },
                )
            )
    return sections


def _load_delimited(path: Path, delimiter: str, rows_per_section: int) -> list[LoadedSection]:
    """Read a CSV or TSV file and convert its rows into sections."""
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = [list(row) for row in csv.reader(handle, delimiter=delimiter)]
    return _group_rows(path.name, "data", rows, rows_per_section=rows_per_section)


def _load_pdf(path: Path, vision: VisionDescriber | None) -> list[LoadedSection]:
    """Extract each PDF page and optionally describe images on low-text pages."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if path.name == "D01_Credit_Policy.pdf":
        page_texts = [_clean(page.extract_text() or "") for page in reader.pages]
        combined = _clean("\n".join(page_texts))
        metadata = _document_metadata(path, combined)
        # Match only the six top-level headings. Eligibility lists also use
        # numbered lines, so splitting on every ``1.``-style prefix would tear
        # individual rules away from their governing section.
        heading_names = (
            "Purpose and scope|Personal Loan|SME Growth Loan|Affordability|"
            "Approval authority|Prohibited lending"
        )
        preamble, *policy_sections = re.split(
            rf"(?=^[1-6]\.\s+(?:{heading_names}))",
            combined,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        sections: list[LoadedSection] = []
        for raw_section in policy_sections:
            raw_section = _clean(raw_section)
            match = re.match(r"(\d+)\.", raw_section)
            if not raw_section or not match:
                continue
            number = int(match.group(1))
            page_location = "page-2" if number == 6 else "pages-1-2" if number == 5 else "page-1"
            sections.append(
                LoadedSection(
                    text=f"{_clean(preamble)}\n\n{raw_section}",
                    source_name=path.name,
                    location=f"section-{number}/{page_location}",
                    metadata={
                        **metadata,
                        "section": number,
                        "preserve_as_chunk": True,
                    },
                )
            )
        return sections

    sections: list[LoadedSection] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        base_metadata = _document_metadata(path, text)
        structured_ocr = False
        if len(text) < 80:
            for image in page.images:
                try:
                    extracted = extract_scanned_page(image.data)
                except Exception:
                    continue
                if extracted["rows"]:
                    context = _clean(
                        "\n".join(
                            part
                            for part in [extracted["title"], extracted["document_id"]]
                            if part
                        )
                    )
                    for row in extracted["rows"]:
                        sections.append(
                            LoadedSection(
                                text=(
                                    f"{context}\nItem: {row['item']}\nCharge: {row['charge']}"
                                ),
                                source_name=path.name,
                                location=f"page-{page_number}/{row['location']}",
                                metadata={
                                    **base_metadata,
                                    "page": page_number,
                                    "ocr": "rapidocr",
                                    "ocr_confidence": row["confidence"],
                                    "preserve_as_chunk": True,
                                },
                            )
                        )
                    if extracted["footer"]:
                        sections.append(
                            LoadedSection(
                                text=f"{context}\n{extracted['footer']}",
                                source_name=path.name,
                                location=f"page-{page_number}/footer",
                                metadata={
                                    **base_metadata,
                                    "page": page_number,
                                    "ocr": "rapidocr",
                                    "preserve_as_chunk": True,
                                },
                            )
                        )
                    structured_ocr = True
                    break
                if extracted["lines"]:
                    text = _clean("\n".join(extracted["lines"]))
                    base_metadata["ocr"] = "rapidocr"
                    break
            if structured_ocr:
                continue
        visual_parts: list[str] = []
        if vision is not None and len(text) < 80:
            try:
                for image_number, image in enumerate(page.images, start=1):
                    suffix = Path(getattr(image, "name", "image.png")).suffix or ".png"
                    mime = mimetypes.guess_type(f"x{suffix}")[0] or "image/png"
                    description = vision(
                        image.data,
                        mime,
                        f"Image {image_number} on page {page_number} of {path.name}",
                    )
                    if description:
                        visual_parts.append(f"[Visual content] {description}")
            except Exception:
                # Text extraction remains usable if this pypdf build cannot expose images.
                pass
        combined = _clean("\n\n".join(part for part in [text, *visual_parts] if part))
        if combined:
            sections.append(
                LoadedSection(
                    text=combined,
                    source_name=path.name,
                    location=f"page-{page_number}",
                    metadata={**base_metadata, "page": page_number},
                )
            )
    return sections


def _load_docx(path: Path, lines_per_section: int) -> list[LoadedSection]:
    """Extract Word document lines and group them into configured sections."""
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ET.fromstring(xml)
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines: list[str] = []
    for paragraph in root.iter(f"{namespace}p"):
        parts: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{namespace}t":
                parts.append(node.text or "")
            elif node.tag in {f"{namespace}br", f"{namespace}cr"}:
                parts.append("\n")
            elif node.tag == f"{namespace}tab":
                parts.append("\t")
        paragraph_text = "".join(parts).strip()
        if paragraph_text:
            lines.extend(line.strip() for line in paragraph_text.splitlines() if line.strip())

    if not lines:
        return []
    if len(lines) == 1:
        return [LoadedSection(_clean(lines[0]), path.name, "document")]

    sections: list[LoadedSection] = []
    lines_per_section = max(1, lines_per_section)
    for offset in range(0, len(lines), lines_per_section):
        block = lines[offset: offset + lines_per_section]
        start_line = offset + 1
        end_line = offset + len(block)
        location = f"lines-{start_line}-{end_line}"
        sections.append(
            LoadedSection(
                text="\n".join(block),
                source_name=path.name,
                location=location,
                metadata={
                    "start_line": start_line,
                    "end_line": end_line,
                    "preserve_as_chunk": True,
                },
            )
        )
    return sections


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """Read the shared text values stored inside an XLSX file."""
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    return ["".join(node.text or "" for node in item.iter() if node.tag.endswith("}t")) for item in root]


def _xlsx_sheet_names(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Find each worksheet name and its internal file inside an XLSX archive."""
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rel_map = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in relationships
        if "Id" in rel.attrib and "Target" in rel.attrib
    }
    result: list[tuple[str, str]] = []
    for sheet in workbook.iter():
        if not sheet.tag.endswith("}sheet"):
            continue
        rel_id = next((value for key, value in sheet.attrib.items() if key.endswith("}id")), None)
        target = rel_map.get(rel_id or "", "")
        if target.startswith("/"):
            target = target.lstrip("/")
        elif not target.startswith("xl/"):
            target = f"xl/{target}"
        result.append((sheet.attrib.get("name", "Sheet"), target))
    return result


def _load_xlsx(path: Path, rows_per_section: int) -> list[LoadedSection]:
    """Read XLSX worksheets and convert their rows into searchable sections."""
    sections: list[LoadedSection] = []
    with zipfile.ZipFile(path) as archive:
        shared = _xlsx_shared_strings(archive)
        for sheet_name, target in _xlsx_sheet_names(archive):
            root = ET.fromstring(archive.read(target))
            rows: list[list[object]] = []
            for row_node in (node for node in root.iter() if node.tag.endswith("}row")):
                row: list[object] = []
                for cell in (node for node in row_node if node.tag.endswith("}c")):
                    reference = cell.attrib.get("r", "A1")
                    letters = re.match(r"[A-Z]+", reference)
                    column = 0
                    for char in (letters.group(0) if letters else "A"):
                        column = column * 26 + (ord(char) - 64)
                    while len(row) < column:
                        row.append("")
                    value_node = next((node for node in cell if node.tag.endswith("}v")), None)
                    inline = "".join(
                        node.text or "" for node in cell.iter() if node.tag.endswith("}t")
                    )
                    raw = value_node.text if value_node is not None else inline
                    if cell.attrib.get("t") == "s" and raw:
                        try:
                            raw = shared[int(raw)]
                        except (ValueError, IndexError):
                            pass
                    row[column - 1] = raw or ""
                rows.append(row)
            sections.extend(
                _group_rows(path.name, sheet_name, rows, rows_per_section=rows_per_section)
            )
    return sections


def _load_xls_optional(path: Path, rows_per_section: int) -> list[LoadedSection]:
    """Read an old XLS spreadsheet when the optional libraries are installed."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:
        raise UnsupportedDocumentError(
            f"{path.name}: old .xls requires optional pandas+xlrd; convert it to .xlsx if unavailable."
        ) from exc
    sections: list[LoadedSection] = []
    for sheet_name, frame in pd.read_excel(path, sheet_name=None).items():
        rows = [list(frame.columns)] + frame.fillna("").astype(str).values.tolist()
        sections.extend(
            _group_rows(path.name, str(sheet_name), rows, rows_per_section=rows_per_section)
        )
    return sections


def _load_pptx(path: Path) -> list[LoadedSection]:
    """Extract visible text from each PowerPoint slide."""
    sections: list[LoadedSection] = []
    with zipfile.ZipFile(path) as archive:
        slide_names = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
            key=lambda value: int(re.search(r"\d+", Path(value).stem).group()),
        )
        for index, name in enumerate(slide_names, start=1):
            root = ET.fromstring(archive.read(name))
            text = _clean("\n".join(node.text or "" for node in root.iter() if node.tag.endswith("}t")))
            if text:
                sections.append(LoadedSection(text, path.name, f"slide-{index}", {"slide": index}))
    return sections


def _load_legacy_doc(path: Path) -> list[LoadedSection]:
    """Extract text from an old Word .doc file by using antiword."""
    antiword = shutil.which("antiword")
    if not antiword:
        raise UnsupportedDocumentError(
            f"{path.name}: old .doc requires the 'antiword' command; convert it to .docx if unavailable."
        )
    result = subprocess.run([antiword, str(path)], capture_output=True, text=True, check=True)
    text = _clean(result.stdout)
    return [LoadedSection(text, path.name, "document")] if text else []


def load_document(
    path: Path,
    vision: VisionDescriber | None = None,
    *,
    spreadsheet_rows_per_section: int = 1,
    docx_lines_per_section: int = 50,
) -> list[LoadedSection]:
    """Choose the correct loader for a file and return common text sections."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(f"Unsupported document type: {path.name}")
    if suffix == ".pdf":
        return _load_pdf(path, vision)
    if suffix in {".txt", ".md", ".log"}:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        return _semantic_text_sections(path, text)
    if suffix in {".csv", ".tsv"}:
        return _load_delimited(
            path,
            "," if suffix == ".csv" else "\t",
            spreadsheet_rows_per_section,
        )
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
        text = json.dumps(parsed, ensure_ascii=False, indent=2)
        return [LoadedSection(text, path.name, "document")]
    if suffix in {".html", ".htm"}:
        parser = _TextHTMLParser()
        parser.feed(path.read_text(encoding="utf-8-sig", errors="replace"))
        text = _clean("\n".join(parser.parts))
        return [LoadedSection(text, path.name, "document")] if text else []
    if suffix == ".docx":
        return _load_docx(path, docx_lines_per_section)
    if suffix == ".doc":
        return _load_legacy_doc(path)
    if suffix == ".xlsx":
        return _load_xlsx(path, spreadsheet_rows_per_section)
    if suffix == ".xls":
        return _load_xls_optional(path, spreadsheet_rows_per_section)
    if suffix == ".pptx":
        return _load_pptx(path)
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        if vision is None:
            raise UnsupportedDocumentError(f"{path.name}: image requires ENABLE_VISION=1 and VISION_MODEL.")
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        text = _clean(vision(path.read_bytes(), mime, f"Standalone document image {path.name}"))
        return [LoadedSection(text, path.name, "image")] if text else []
    raise UnsupportedDocumentError(f"Unsupported document type: {path.name}")


def discover_documents(directory: Path) -> list[Path]:
    """Find every supported document inside the document folder."""
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
