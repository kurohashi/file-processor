"""CLI batch processor for ingesting all complaint documents in the data/ folder."""

import argparse
import logging
from pathlib import Path

from app.config import get_settings
from app.database import DatabaseManager
from app.email_service import EmailService
from app.exporter import OutputExporter
from app.ingestion import SUPPORTED_EXTENSIONS, DocumentIngestionError
from app.job_manager import JobManager
from app.llm_client import LLMClient
from app.logger import setup_logging
from app.vector_store import VectorStoreManager
from app.workflow import DocumentWorkflowOrchestrator


def run_batch(data_dir: Path) -> None:
    """Process all eligible .txt, .pdf, and .docx documents in data_dir."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger("batch_process")
    settings.ensure_directories()

    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = sorted(
        p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        logger.warning("No eligible documents found in %s", data_dir)
        return

    vector_store = VectorStoreManager(settings)
    llm_client = LLMClient(settings)
    db = DatabaseManager(settings.database_url)
    orchestrator = DocumentWorkflowOrchestrator(settings, vector_store, llm_client, db=db)
    email_service = EmailService(settings)
    exporter = OutputExporter(settings)
    job_manager = JobManager(orchestrator, db, email_service, exporter)

    logger.info("Starting batch processing for %d files in %s", len(files), data_dir)
    succeeded = 0
    failed = 0

    for file_path in files:
        try:
            result = job_manager.process_file_sync(file_path)
            succeeded += 1
            logger.info(
                "Processed %s -> case_id=%s, status=%s, email=%s",
                file_path.name,
                result.case_db_id,
                result.extracted_data.overall_case_status,
                result.email_delivery_status,
            )
        except DocumentIngestionError as exc:
            failed += 1
            logger.error("Skipping %s: %s", file_path.name, exc)
        except Exception as exc:
            failed += 1
            logger.exception("Unexpected error processing %s: %s", file_path.name, exc)

    job_manager.shutdown()
    logger.info("Batch processing finished: %d succeeded, %d failed", succeeded, failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process customer complaint documents.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=get_settings().data_dir,
        help="Path to directory containing .txt, .pdf, or .docx complaint files.",
    )
    args = parser.parse_args()
    run_batch(args.data_dir)
