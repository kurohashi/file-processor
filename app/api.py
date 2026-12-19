"""Flask REST API for document upload, background job tracking, case retrieval, and vector search."""

import logging
import uuid
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from app.config import Settings, get_settings
from app.database import DatabaseManager
from app.email_service import EmailService
from app.exporter import OutputExporter
from app.ingestion import SUPPORTED_EXTENSIONS
from app.job_manager import JobManager
from app.llm_client import LLMClient
from app.logger import setup_logging
from app.vector_store import VectorStoreManager
from app.workflow import DocumentWorkflowOrchestrator

logger = logging.getLogger(__name__)


def create_app(
    settings: Optional[Settings] = None,
    in_memory_vector: bool = False,
) -> Flask:
    """Create and configure the Flask application."""
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)
    cfg.ensure_directories()

    vector_store = VectorStoreManager(cfg, in_memory=in_memory_vector)
    llm_client = LLMClient(cfg)
    db = DatabaseManager(cfg.database_url)
    orchestrator = DocumentWorkflowOrchestrator(cfg, vector_store, llm_client, db=db)
    email_service = EmailService(cfg)
    exporter = OutputExporter(cfg)
    job_manager = JobManager(orchestrator, db, email_service, exporter)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_size_mb * 1024 * 1024
    app.config["SETTINGS"] = cfg
    app.config["DB"] = db
    app.config["VECTOR_STORE"] = vector_store
    app.config["JOB_MANAGER"] = job_manager

    @app.errorhandler(413)
    def file_too_large(_error):
        return jsonify(
            {"error": f"File size exceeds the {cfg.max_upload_size_mb} MB limit."}
        ), 413

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "healthy",
                "llm_provider": llm_client.provider,
                "vector_chunks_count": vector_store.count(),
            }
        ), 200

    @app.route("/api/upload", methods=["POST"])
    def upload_document():
        if "file" not in request.files:
            return jsonify({"error": "No 'file' field found in multipart request body."}), 400

        uploaded = request.files["file"]
        if not uploaded.filename:
            return jsonify({"error": "Empty filename."}), 400

        safe_name = secure_filename(uploaded.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return jsonify({"error": "not supported file"}), 400

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        dest_path = cfg.upload_dir / f"{doc_id}_{safe_name}"
        uploaded.save(str(dest_path))

        job_info = job_manager.submit_file(dest_path, document_id=doc_id)
        return jsonify(
            {
                "message": "File accepted for background processing.",
                "job_id": job_info["job_id"],
                "document_id": job_info["document_id"],
                "status": job_info["status"],
                "status_url": f"/api/jobs/{job_info['job_id']}",
            }
        ), 202

    @app.route("/api/batch", methods=["POST"])
    def trigger_batch():
        payload = request.get_json(silent=True) or {}
        target_dir = Path(payload.get("data_dir", str(cfg.data_dir)))
        if not target_dir.exists() or not target_dir.is_dir():
            return jsonify({"error": f"Directory not found: {target_dir}"}), 404

        eligible_files = sorted(
            p for p in target_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not eligible_files:
            return jsonify({"error": f"No supported files found in {target_dir}"}), 400

        queued_jobs = []
        for file_path in eligible_files:
            job_info = job_manager.submit_file(file_path)
            queued_jobs.append(
                {
                    "filename": file_path.name,
                    "job_id": job_info["job_id"],
                    "document_id": job_info["document_id"],
                    "status": job_info["status"],
                }
            )

        return jsonify(
            {
                "message": f"Queued {len(queued_jobs)} files for background processing.",
                "jobs": queued_jobs,
            }
        ), 202

    @app.route("/api/jobs/<job_id>", methods=["GET"])
    def get_job_status(job_id: str):
        job = db.get_job(job_id)
        if not job:
            return jsonify({"error": f"Job '{job_id}' not found."}), 404
        return jsonify(job), 200

    @app.route("/api/cases", methods=["GET"])
    def list_cases():
        cases = db.list_cases()
        return jsonify({"count": len(cases), "cases": cases}), 200

    @app.route("/api/cases/<int:case_id>", methods=["GET"])
    def get_case(case_id: int):
        case = db.get_case(case_id)
        if not case:
            return jsonify({"error": f"Case {case_id} not found."}), 404
        return jsonify(case), 200

    @app.route("/api/search", methods=["POST"])
    def vector_search():
        payload = request.get_json(silent=True) or {}
        query = (payload.get("query") or "").strip()
        if not query:
            return jsonify({"error": "Request JSON must include a non-empty 'query'."}), 400

        top_k = int(payload.get("top_k", cfg.vector_top_k))
        document_id = payload.get("document_id")
        results = vector_store.search(query=query, top_k=top_k, document_id=document_id)
        return jsonify({"query": query, "count": len(results), "results": results}), 200

    return app
