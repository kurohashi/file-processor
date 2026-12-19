"""3-stage LangChain RAG workflow orchestration with duplicate-complaint guardrail."""

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from langchain_core.runnables import RunnableLambda, RunnableParallel

from app.config import Settings
from app.database import DatabaseManager
from app.ingestion import load_document, split_documents
from app.llm_client import LLMClient, generate_duplicate_complaint_email
from app.schemas import ProcessedCaseResult
from app.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class DocumentWorkflowOrchestrator:
    """Orchestrates document ingestion, Chroma RAG retrieval, duplicate checks, and AI tasks."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreManager,
        llm_client: LLMClient,
        db: Optional[DatabaseManager] = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.db = db

    def _find_open_duplicate(
        self, fingerprint_text: str, current_doc_id: str
    ) -> Optional[tuple[Dict[str, Any], float]]:
        """Return (existing_case, similarity) if a similar non-closed complaint exists."""
        if self.db is None:
            return None

        matches = self.vector_store.find_similar_complaints(
            fingerprint_text=fingerprint_text,
            exclude_document_id=current_doc_id,
            threshold=self.settings.duplicate_similarity_threshold,
        )
        for match in matches:
            prev_doc_id = match.get("document_id")
            if not prev_doc_id:
                continue
            existing_case = self.db.get_case_by_document_id(prev_doc_id)
            if not existing_case:
                continue
            prev_status = (
                existing_case.get("extracted_data", {}).get("overall_case_status", "")
            ).strip().lower()
            if prev_status != "closed":
                logger.info(
                    "Duplicate open complaint detected: current=%s matches case_id=%s (doc=%s, similarity=%.4f, status=%s)",
                    current_doc_id,
                    existing_case.get("id"),
                    prev_doc_id,
                    match["similarity"],
                    prev_status,
                )
                return existing_case, float(match["similarity"])
        return None

    def process_document(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
    ) -> ProcessedCaseResult:
        """Run the end-to-end LangChain RAG workflow for a single document."""
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:12]}"
        filename = Path(file_path).name
        logger.info("Starting LangChain workflow for file=%s document_id=%s", filename, doc_id)

        # Stage 1: LangChain Document Loader -> RecursiveCharacterTextSplitter -> Chroma
        docs = load_document(file_path)
        chunks = split_documents(
            docs=docs,
            document_id=doc_id,
            filename=filename,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunk_count = self.vector_store.add_documents(chunks)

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

        # Guardrail: Check vector similarity against previously registered non-closed complaints
        fingerprint_text = self.vector_store.build_complaint_fingerprint(
            name=extracted_data.customer_name,
            email=extracted_data.email,
            phone_number=extracted_data.phone_number,
            complaint=extracted_data.issue_description,
        )
        duplicate_match = self._find_open_duplicate(fingerprint_text, current_doc_id=doc_id)

        # Always store the new complaint fingerprint in ChromaDB alongside its chunks
        self.vector_store.add_complaint_fingerprint(
            document_id=doc_id,
            filename=filename,
            fingerprint_text=fingerprint_text,
        )

        # Stage 3: Generate Email (duplicate notice if open match exists) & Internal Case Summary
        if duplicate_match is not None:
            existing_case, similarity = duplicate_match
            customer_email = generate_duplicate_complaint_email(extracted_data, existing_case)
            case_summary = self.llm_client.generate_case_summary(retrieved_context, extracted_data)
            return ProcessedCaseResult(
                document_id=doc_id,
                filename=filename,
                chunk_count=chunk_count,
                extracted_data=extracted_data,
                customer_email=customer_email,
                case_summary=case_summary,
                is_duplicate=True,
                duplicate_of_case_id=existing_case.get("id"),
                similarity_score=similarity,
            )

        parallel_tasks = RunnableParallel(
            customer_email=RunnableLambda(
                lambda x: self.llm_client.generate_customer_email(x["context"], x["extracted"])
            ),
            case_summary=RunnableLambda(
                lambda x: self.llm_client.generate_case_summary(x["context"], x["extracted"])
            ),
        )
        outputs = parallel_tasks.invoke(
            {"context": retrieved_context, "extracted": extracted_data}
        )

        return ProcessedCaseResult(
            document_id=doc_id,
            filename=filename,
            chunk_count=chunk_count,
            extracted_data=extracted_data,
            customer_email=outputs["customer_email"],
            case_summary=outputs["case_summary"],
        )
