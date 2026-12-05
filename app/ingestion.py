"""Document ingestion: loading .txt, .pdf, .docx files and chunking text."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from docx import Document as DocxDocument
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


class DocumentIngestionError(Exception):
    """Raised when a document cannot be read or is unsupported."""


@dataclass
class TextChunk:
    """A single chunk of text extracted from a source document."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a .txt, .pdf, or .docx file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentIngestionError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentIngestionError(
            f"Unsupported file format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        if ext == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace")
        elif ext == ".pdf":
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages)
        elif ext == ".docx":
            doc = DocxDocument(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            tables_text = []
            for table in doc.tables:
                for row in table.rows:
                    row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_vals:
                        tables_text.append(" | ".join(row_vals))
            text = "\n".join(paragraphs + tables_text)
        else:
            raise DocumentIngestionError(f"Unsupported extension: {ext}")
    except DocumentIngestionError:
        raise
    except Exception as exc:
        logger.exception("Failed to read file %s", path)
        raise DocumentIngestionError(f"Failed to parse '{path.name}': {exc}") from exc

    cleaned = normalize_text(text)
    if not cleaned:
        raise DocumentIngestionError(f"Document '{path.name}' contains no extractable text.")
    return cleaned


def normalize_text(text: str) -> str:
    """Normalize line endings and excessive whitespace while preserving paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    document_id: str,
    filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[TextChunk]:
    """Split text into overlapping character chunks aligned on word/sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    if len(text) <= chunk_size:
        return [
            TextChunk(
                chunk_id=f"{document_id}_chunk_0",
                document_id=document_id,
                filename=filename,
                chunk_index=0,
                text=text,
            )
        ]

    chunks: List[TextChunk] = []
    start = 0
    idx = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on newline or space near the end of the window
            split_pos = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if split_pos > start + chunk_size // 2:
                end = split_pos

        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}_chunk_{idx}",
                    document_id=document_id,
                    filename=filename,
                    chunk_index=idx,
                    text=chunk_str,
                )
            )
            idx += 1

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks
