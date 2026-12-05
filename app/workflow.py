"""3-stage RAG workflow orchestration: Vector Indexing -> Extraction -> Email & Case Summary."""

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.config import Settings
from app.ingestion import chunk_text, extract_text_from_file
from app.llm_client import LLMClient
from app.schemas import ProcessedCaseResult
from app.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class DocumentWorkflowOrchestrator:
    """Orchestrates document ingestion, vector RAG retrieval, and 3 AI tasks."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreManager,
        llm_client: LLMClient,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.llm_client = llm_client

    def process_document(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
    ) -> ProcessedCaseResult:
        """Run the end-to-end RAG workflow for a single document."""
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:12]}"
        filename = Path(file_path).name
        logger.info("Starting workflow for file=%s document_id=%s", filename, doc_id)

        # Stage 1: Document Ingestion & Vector Embeddings
        raw_text = extract_text_from_file(file_path)
        chunks = chunk_text(
            text=raw_text,
            document_id=doc_id,
            filename=filename,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunk_count = self.vector_store.add_chunks(chunks)

        # Stage 2: Vector Search -> Structured Information Extraction (Pydantic)
        retrieved_context = self.vector_store.retrieve_context_for_document(
            document_id=doc_id,
            top_k=self.settings.vector_top_k,
        )
        extracted_data = self.llm_client.extract_complaint_details(retrieved_context)
        logger.info(
            "Extracted structured data for document_id=%s (customer=%s, status=%s)",
            doc_id,
            extracted_data.customer_name,
            extracted_data.overall_case_status,
        )

        # Stage 3: Parallel AI tasks -> Customer Email & Internal Case Summary
        with ThreadPoolExecutor(max_workers=2) as pool:
            email_future = pool.submit(
                self.llm_client.generate_customer_email, retrieved_context, extracted_data
            )
            summary_future = pool.submit(
                self.llm_client.generate_case_summary, retrieved_context, extracted_data
            )
            customer_email = email_future.result()
            case_summary = summary_future.result()

        return ProcessedCaseResult(
            document_id=doc_id,
            filename=filename,
            chunk_count=chunk_count,
            extracted_data=extracted_data,
            customer_email=customer_email,
            case_summary=case_summary,
        )
