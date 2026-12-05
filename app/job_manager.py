"""Background job manager for asynchronous document processing."""

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

from app.database import DatabaseManager
from app.email_service import EmailService
from app.exporter import OutputExporter
from app.schemas import ProcessedCaseResult
from app.workflow import DocumentWorkflowOrchestrator

logger = logging.getLogger(__name__)


class JobManager:
    """Executes document RAG workflows in background threads and tracks job state in SQL DB."""

    def __init__(
        self,
        orchestrator: DocumentWorkflowOrchestrator,
        db: DatabaseManager,
        email_service: EmailService,
        exporter: OutputExporter,
        max_workers: int = 4,
    ) -> None:
        self.orchestrator = orchestrator
        self.db = db
        self.email_service = email_service
        self.exporter = exporter
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="doc-worker")
        self._export_lock = threading.Lock()

    def submit_file(self, file_path: Path, document_id: Optional[str] = None) -> Dict[str, str]:
        """Queue a document for background processing and return job metadata."""
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:12]}"
        self.db.create_job(job_id=job_id, filename=Path(file_path).name, document_id=doc_id)
        self.executor.submit(self._run_job, job_id, Path(file_path), doc_id)
        logger.info("Queued background job_id=%s for file=%s", job_id, Path(file_path).name)
        return {"job_id": job_id, "document_id": doc_id, "status": "queued"}

    def _run_job(self, job_id: str, file_path: Path, document_id: str) -> None:
        """Background worker that executes the workflow, sends email, and persists results."""
        self.db.update_job(job_id, status="processing")
        try:
            result = self.process_file_sync(file_path, document_id=document_id)
            self.db.update_job(job_id, status="completed", case_id=result.case_db_id)
            logger.info("Completed job_id=%s case_id=%s", job_id, result.case_db_id)
        except Exception as exc:
            logger.exception("Background job_id=%s failed", job_id)
            self.db.update_job(job_id, status="failed", error_message=str(exc))

    def process_file_sync(
        self, file_path: Path, document_id: Optional[str] = None
    ) -> ProcessedCaseResult:
        """Run the full pipeline synchronously (used by background workers and CLI batch)."""
        result = self.orchestrator.process_document(file_path=file_path, document_id=document_id)
        delivery_status = self.email_service.send_email(result.customer_email)
        result.email_delivery_status = delivery_status

        case_id = self.db.save_case_result(result)
        result.case_db_id = case_id

        with self._export_lock:
            self.exporter.export_case(result)
            all_cases = self.db.list_cases()
            self.exporter.export_final_report(all_cases)

        return result

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the background thread pool."""
        self.executor.shutdown(wait=wait)
