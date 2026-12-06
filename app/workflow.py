"""3-stage LangChain RAG workflow orchestration using RunnableParallel."""

import logging
import uuid
from pathlib import Path
from typing import Optional

from langchain_core.runnables import RunnableLambda, RunnableParallel

from app.config import Settings
from app.ingestion import load_document, split_documents
from app.llm_client import LLMClient
from app.schemas import ProcessedCaseResult
from app.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class DocumentWorkflowOrchestrator:
    """Orchestrates document ingestion, Chroma RAG retrieval, and 3 LangChain AI tasks."""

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

        # Stage 3: LangChain RunnableParallel -> Customer Email & Internal Case Summary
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
