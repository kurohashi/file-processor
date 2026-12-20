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
    assert "@" in ext["email"]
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
    assert resp.get_json() == {"error": "not supported file"}


def test_flask_api_rejects_file_over_10mb(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    oversized = b"a" * (10 * 1024 * 1024 + 1024)
    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(oversized), "huge.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 413
    assert "10 MB" in resp.get_json()["error"]


def _wait_for_job(client, job_id: str) -> dict:
    for _ in range(40):
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.get_json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish in time")


def test_duplicate_open_complaint_sends_already_registered_email_and_stores_both(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    open_complaint = (
        "Customer Name: Alex Rivera\n"
        "Email: alex.rivera@example.com\n"
        "Phone Number: +1-555-0101\n"
        "Complaint Category: Billing\n"
        "Complaint: Yes\n"
        "Escalation Required: No\n"
        "Supporting Document Available: No\n"
        "Overall Case Status: Open\n"
        "Issue Description: Charged twice for monthly subscription renewal.\n"
        "Resolution Provided: Pending finance verification.\n"
    ).encode("utf-8")

    # 1st upload
    r1 = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(open_complaint), "alex_1.txt")},
        content_type="multipart/form-data",
    )
    j1 = _wait_for_job(client, r1.get_json()["job_id"])
    assert j1["status"] == "completed"
    case1 = client.get(f"/api/cases/{j1['case_id']}").get_json()
    assert "already registered" not in case1["customer_email"]["subject"].lower()

    count_after_first = app.config["VECTOR_STORE"].count()

    # 2nd upload (same name, email, mobile, complaint while case1 is still Open)
    r2 = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(open_complaint), "alex_2.txt")},
        content_type="multipart/form-data",
    )
    j2 = _wait_for_job(client, r2.get_json()["job_id"])
    assert j2["status"] == "completed"
    case2 = client.get(f"/api/cases/{j2['case_id']}").get_json()

    # Email states complaint is already registered and repeats previous resolution
    assert "already registered" in case2["customer_email"]["subject"].lower()
    assert "already registered" in case2["customer_email"]["body"].lower()
    assert "Pending finance verification." in case2["customer_email"]["body"]

    # Both complaints are definitely stored in SQL DB and Vector DB
    assert client.get("/api/cases").get_json()["count"] == 2
    assert app.config["VECTOR_STORE"].count() > count_after_first


def test_duplicate_closed_complaint_does_not_send_already_registered_email(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    closed_complaint = (
        "Customer Name: Sam Lee\n"
        "Email: sam.lee@example.com\n"
        "Phone Number: +1-555-0202\n"
        "Complaint Category: Delivery\n"
        "Complaint: Yes\n"
        "Escalation Required: No\n"
        "Supporting Document Available: No\n"
        "Overall Case Status: Closed\n"
        "Issue Description: Package arrived damaged during shipping.\n"
        "Resolution Provided: Replacement shipped and confirmed delivered.\n"
    ).encode("utf-8")

    r1 = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(closed_complaint), "sam_1.txt")},
        content_type="multipart/form-data",
    )
    j1 = _wait_for_job(client, r1.get_json()["job_id"])
    assert j1["status"] == "completed"

    # 2nd upload matching a CLOSED complaint should be processed normally (no duplicate email)
    r2 = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(closed_complaint), "sam_2.txt")},
        content_type="multipart/form-data",
    )
    j2 = _wait_for_job(client, r2.get_json()["job_id"])
    assert j2["status"] == "completed"
    case2 = client.get(f"/api/cases/{j2['case_id']}").get_json()
    assert "already registered" not in case2["customer_email"]["subject"].lower()
    assert client.get("/api/cases").get_json()["count"] == 2


def test_email_template_has_structured_paragraphs(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    payload = (
        "Customer Name: Jordan Patel\n"
        "Email: jordan.patel@example.com\n"
        "Phone Number: +1-555-0303\n"
        "Complaint Category: Technical Support\n"
        "Complaint: Yes\n"
        "Escalation Required: No\n"
        "Supporting Document Available: No\n"
        "Overall Case Status: In Progress\n"
        "Issue Description: Cannot reset account password from the login page.\n"
        "Resolution Provided: Password reset link emailed to customer.\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(payload), "jordan.txt")},
        content_type="multipart/form-data",
    )
    job = _wait_for_job(client, resp.get_json()["job_id"])
    assert job["status"] == "completed"
    case = client.get(f"/api/cases/{job['case_id']}").get_json()
    body = case["customer_email"]["body"]

    assert "Dear Jordan Patel,\n\n" in body
    assert "\n\nIssue Summary:\n" in body
    assert "\n\nCurrent Status & Resolution:\n" in body
    assert "- Case Status: In Progress\n" in body
    assert "- Resolution Provided: Password reset link emailed to customer.\n" in body
    assert "\n\nSincerely,\nCustomer Support Team" in body


def test_get_settings_overrides_stale_env(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("FLASK_PORT", "9999")
    settings = get_settings()
    # .env sets FLASK_PORT=8100 and override=True ensures .env wins over stale shell values
    assert settings.flask_port != 9999


def test_ingestion_empty_file_raises_error(tmp_path: Path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(DocumentIngestionError):
        extract_text_from_file(empty_file)


def test_api_validation_and_404_errors(test_settings: Settings):
    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    # Missing file field
    assert client.post("/api/upload", data={}).status_code == 400

    # Empty filename
    assert (
        client.post(
            "/api/upload",
            data={"file": (io.BytesIO(b"hello"), "")},
            content_type="multipart/form-data",
        ).status_code
        == 400
    )

    # Empty search query
    assert client.post("/api/search", json={"query": "   "}).status_code == 400

    # Unknown job and case IDs
    assert client.get("/api/jobs/job_nonexistent").status_code == 404
    assert client.get("/api/cases/99999").status_code == 404


def test_api_batch_processing_and_final_report_csv(test_settings: Settings, tmp_path: Path):
    import csv

    app = create_app(settings=test_settings, in_memory_vector=True)
    client = app.test_client()

    # Missing directory -> 404
    assert client.post("/api/batch", json={"data_dir": str(tmp_path / "missing")}).status_code == 404

    # Empty directory -> 400
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert client.post("/api/batch", json={"data_dir": str(empty_dir)}).status_code == 400

    # Batch process all sample files in data/
    resp = client.post("/api/batch", json={"data_dir": "data"})
    assert resp.status_code == 202
    jobs = resp.get_json()["jobs"]
    assert len(jobs) == 4

    for job_info in jobs:
        result = _wait_for_job(client, job_info["job_id"])
        assert result["status"] == "completed", f"Batch job failed: {result}"

    assert client.get("/api/cases").get_json()["count"] == 4

    report_path = test_settings.output_dir / "final_report.csv"
    assert report_path.exists()
    with report_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    expected_cols = {
        "customer_name",
        "email",
        "phone_number",
        "complaint_category",
        "issue_description",
        "resolution_provided",
        "complaint",
        "escalation_required",
        "supporting_document_available",
        "overall_case_status",
        "case_overview",
        "key_issue",
        "action_taken",
        "current_status",
        "recommended_next_action",
        "email_delivery_status",
    }
    assert expected_cols.issubset(set(rows[0].keys()))


def test_email_service_delivery_statuses(test_settings: Settings):
    from app.email_service import EmailService
    from app.schemas import CustomerEmail

    svc = EmailService(test_settings)
    assert (
        svc.send_email(
            CustomerEmail(recipient_email="Not Provided", subject="S", body="B")
        )
        == "skipped_no_valid_email"
    )
    assert (
        svc.send_email(
            CustomerEmail(recipient_email="invalid-email", subject="S", body="B")
        )
        == "skipped_no_valid_email"
    )
    assert (
        svc.send_email(
            CustomerEmail(recipient_email="user@example.com", subject="S", body="B")
        )
        == "simulated_saved_locally"
    )

    disabled_settings = Settings(
        data_dir=test_settings.data_dir,
        upload_dir=test_settings.upload_dir,
        output_dir=test_settings.output_dir,
        chroma_persist_dir=test_settings.chroma_persist_dir,
        database_url=test_settings.database_url,
        smtp_host="",
        send_emails_on_process=False,
    )
    disabled_svc = EmailService(disabled_settings)
    assert (
        disabled_svc.send_email(
            CustomerEmail(recipient_email="user@example.com", subject="S", body="B")
        )
        == "disabled_saved_locally"
    )


def test_vector_store_collection_scoped_by_provider(test_settings: Settings):
    from app.vector_store import VectorStoreManager

    vs = VectorStoreManager(test_settings, in_memory=True)
    assert vs.store._collection.name.startswith(test_settings.chroma_collection_name + "_")
