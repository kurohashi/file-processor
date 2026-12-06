"""Document ingestion using LangChain document loaders and RecursiveCharacterTextSplitter."""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

_LOADER_MAP = {
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8"),
    ".pdf": lambda p: PyPDFLoader(str(p)),
    ".docx": lambda p: Docx2txtLoader(str(p)),
}


class DocumentIngestionError(Exception):
    """Raised when a document cannot be read or is unsupported."""


def load_document(file_path: Path) -> List[Document]:
    """Load a .txt, .pdf, or .docx file into LangChain Document objects."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentIngestionError(f"File not found: {path}")

    ext = path.suffix.lower()
    loader_factory = _LOADER_MAP.get(ext)
    if not loader_factory:
        raise DocumentIngestionError(
            f"Unsupported file format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        docs = loader_factory(path).load()
    except Exception as exc:
        logger.exception("Failed to load file %s", path)
        raise DocumentIngestionError(f"Failed to parse '{path.name}': {exc}") from exc

    non_empty = [d for d in docs if d.page_content.strip()]
    if not non_empty:
        raise DocumentIngestionError(f"Document '{path.name}' contains no extractable text.")
    return non_empty


def extract_text_from_file(file_path: Path) -> str:
    """Load a document and return its combined plain text."""
    docs = load_document(file_path)
    return "\n\n".join(d.page_content.strip() for d in docs)


def split_documents(
    docs: List[Document],
    document_id: str,
    filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Document]:
    """Split LangChain Documents into overlapping chunks with normalized metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "document_id": document_id,
                "filename": filename,
                "chunk_index": idx,
                "chunk_id": f"{document_id}_chunk_{idx}",
            }
        )
    return chunks
