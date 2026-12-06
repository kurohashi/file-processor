"""Unit and integration tests for the RAG Document Processor & Flask API."""

import io
import time
from pathlib import Path

import pytest

from app.api import create_app
from app.config import Settings
from app.ingestion import DocumentIngestionError, extract_text_from_file, load_document, split_documents


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated temporary Settings for each test."""
    return Settings(
        data_dir=Path("data"),
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "output",
        chroma_persist_dir=tmp_path / "chroma_db",
        database_url=f"sqlite:///{tmp_path / 'test_cases.db'}",
        llm_provider="local_fallback",
        embedding_provider="local",
        smtp_host="",
        send_emails_on_process=True,
    )


def test_ingestion_supported_formats():
    txt = extract_text_from_file(Path("data/complaint_001.txt"))
    docx = extract_text_from_file(Path("data/complaint_003.docx"))
    pdf = extract_text_from_file(Path("data/complaint_004.pdf"))

    assert "Priya Sharma" in txt
    assert "Elena Rostova" in docx
    assert "David Okafor" in pdf


def test_ingestion_errors(tmp_path: Path):
    bad_file = tmp_path / "image.png"
    bad_file.write_bytes(b"fake")
    with pytest.raises(DocumentIngestionError):
        extract_text_from_file(bad_file)

    with pytest.raises(DocumentIngestionError):
        extract_text_from_file(tmp_path / "does_not_exist.txt")


def test_split_documents():
    docs = load_document(Path("data/complaint_001.txt"))
    chunks = split_documents(docs, document_id="doc_1", filename="complaint_001.txt", chunk_size=200, chunk_overlap=50)
    assert len(chunks) >= 2
    assert chunks[0].metadata["chunk_id"] == "doc_1_chunk_0"
    assert chunks[0].metadata["document_id"] == "doc_1"


def test_flask_api_upload_background_job_and_search(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    # 1. Health check
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "healthy"

    # 2. Upload a file via multipart form-data
    file_bytes = Path("data/complaint_001.txt").read_bytes()
    upload_resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(file_bytes), "complaint_001.txt")},
        content_type="multipart/form-data",
    )
    assert upload_resp.status_code == 202
    upload_data = upload_resp.get_json()
    job_id = upload_data["job_id"]
    doc_id = upload_data["document_id"]

    # 3. Poll background job until completed
    job_data = None
    for _ in range(40):
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        job_data = resp.get_json()
        if job_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert job_data is not None
    assert job_data["status"] == "completed", f"Job failed: {job_data}"
    case_id = job_data["case_id"]
    assert case_id is not None

    # 4. Verify SQL DB case record
    case_resp = client.get(f"/api/cases/{case_id}")
    assert case_resp.status_code == 200
    case_json = case_resp.get_json()
    ext = case_json["extracted_data"]
    assert ext["customer_name"] == "Priya Sharma"
    assert ext["email"] == "priya.sharma@example.com"
    assert ext["complaint"] == "Yes"
    assert ext["escalation_required"] == "Yes"
    assert ext["supporting_document_available"] == "Yes"
    assert ext["overall_case_status"] == "Escalated"

    summ = case_json["case_summary"]
    assert summ["case_overview"]
    assert summ["key_issue"]
    assert summ["action_taken"]
    assert summ["current_status"]
    assert summ["recommended_next_action"]

    mail = case_json["customer_email"]
    assert "Priya Sharma" in mail["body"]
    assert mail["delivery_status"] == "simulated_saved_locally"

    # 5. Verify vector search endpoint
    search_resp = client.post(
        "/api/search",
        json={"query": "duplicate charge annual Pro Plan", "top_k": 3, "document_id": doc_id},
    )
    assert search_resp.status_code == 200
    search_json = search_resp.get_json()
    assert search_json["count"] >= 1

    # 6. Verify output artifacts & final_report.csv
    assert (test_settings.output_dir / "final_report.csv").exists()
    assert list((test_settings.output_dir / "structured_data").glob("*.json"))
    assert list((test_settings.output_dir / "customer_emails").glob("*.txt"))
    assert list((test_settings.output_dir / "case_summaries").glob("*.json"))


def test_flask_api_rejects_unsupported_extension(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"abc"), "malware.exe")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
