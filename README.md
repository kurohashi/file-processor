# RAG-Based Document Processor & AI Customer Complaint Workflow

An end-to-end Python & Flask application for **Project 1 – AI-Powered Document Processing & Business Workflow**, enhanced with **ChromaDB vector embeddings**, **semantic RAG retrieval**, **background job execution**, **SQLite persistence**, and **automated customer email dispatch**.

---

## Problem Statement

Customer support teams receive high volumes of unstructured complaint and query documents across `.txt`, `.pdf`, and `.docx` formats. Manually reading each document, extracting customer/case details, drafting grounded customer responses, and writing internal management summaries is slow, error-prone, and difficult to audit.

## Solution Overview

This application provides a **Flask REST API** and **CLI batch processor** that:
1. Accepts uploaded complaint documents (`.txt`, `.pdf`, `.docx`) via `POST /api/upload` or batch-processes a `data/` folder.
2. Runs a **background job** (`ThreadPoolExecutor` + SQL job tracker) to extract text, chunk it, and store vector embeddings in **ChromaDB**.
3. Uses **targeted vector search** to retrieve relevant document chunks and orchestrates a **3-stage AI workflow**:
   - **Stage 1 — Structured Information Extraction** (`ExtractedComplaint` Pydantic schema)
   - **Stage 2 — Automated Customer Response Email** (`CustomerEmail` Pydantic schema, grounded multi-paragraph template)
   - **Stage 3 — Internal Management Case Summary** (`CaseSummary` Pydantic schema)
4. Enforces **guardrails** before finalizing:
   - Rejects files over **10 MB** (`413`) and unsupported extensions (`400`, `{"error": "not supported file"}`).
   - Detects duplicate/similar **open (non-closed)** complaints via vector similarity across `name`, `email`, `mobile`, and `complaint`, sending an "already registered" email that repeats the previous resolution.
5. Persists **every** complaint in both **SQLite (via SQLAlchemy)** and **ChromaDB** (chunks + fingerprint vector).
6. Triggers an email to the customer via **SMTP** (e.g., Brevo) or saves locally to `output/customer_emails/` when SMTP is not configured.
7. Exports structured JSONs, emails, case summaries, and a consolidated `output/final_report.csv`.

---

## Guardrails

- **Max Upload Size**: `MAX_UPLOAD_SIZE_MB` (default `10` MB) enforced by Flask `MAX_CONTENT_LENGTH`; oversized uploads return HTTP `413`.
- **File Extension Validation**: Only `.txt`, `.pdf`, and `.docx` files are accepted; all others return HTTP `400` with `{"error": "not supported file"}`.
- **Duplicate Complaint Detection (Vector Similarity)**:
  - Builds a canonical complaint fingerprint from `Customer Name`, `Email`, `Phone Number`, and `Issue Description`.
  - Computes cosine similarity against previously stored fingerprint vectors in ChromaDB (`DUPLICATE_SIMILARITY_THRESHOLD`, default `0.80`).
  - Only triggers when the matched previous case in SQLite is **not closed** (`overall_case_status != "Closed"`).
  - Sends a formatted **"Complaint Already Registered"** email referencing the existing case ID, status, and **previous resolution**.
  - **Always persists** the newly uploaded complaint in both the **SQL DB** and **ChromaDB** (chunks + fingerprint vector).
- **Provider-Scoped Chroma Collections**: Collections are automatically suffixed by embedding provider (`_gemini`, `_openai`, `_onnx`, `_local`) to prevent vector dimension mismatches when switching providers.
- **Always-Fresh `.env` Loading**: `app/config.py` loads `<repo>/.env` with `override=True` on every run so stale shell environment variables are ignored.

---

## Architecture Diagram

```mermaid
flowchart TD
    A["Client / data/ Folder"] -->|"POST /api/upload or batch_process.py"| B["Flask API / JobManager"]
    B -->|"202 Accepted (job_id)"| A
    B -->|"Background ThreadPoolExecutor"| C["Document Ingestion (.txt, .pdf, .docx)"]
    C --> D["Text Chunking (overlap=100)"]
    D --> E["ChromaDB Vector Store"]
    E -->|"Targeted Vector Search (RAG)"| F["Stage 1: Structured Extraction (Pydantic)"]
    F --> G["Stage 2: Customer Email Generation"]
    F --> H["Stage 3: Internal Case Summary"]
    G --> I["Email Service (SMTP / Local Outbox)"]
    F & G & H --> J["SQLAlchemy SQLite DB (customers, cases, jobs)"]
    F & G & H --> K["Output Exporter (output/ + final_report.csv)"]
```

---

## Technology Stack

- **Web Framework**: Flask 3.x
- **Data Validation & Structured Output**: Pydantic v2
- **GenAI Orchestration**: LangChain (`ChatPromptTemplate`, `.with_structured_output()`, `RunnableParallel`)
- **Vector Database**: ChromaDB via `langchain-chroma` (with local ONNX `all-MiniLM-L6-v2`, OpenAI, Gemini, or deterministic hashing n-gram fallback)
- **LLM Providers**: `ChatOpenAI`, `ChatGoogleGenerativeAI`, `ChatOllama`, or zero-config `local_fallback`
- **SQL Database**: SQLite + SQLAlchemy 2.x
- **Document Loaders & Splitting**: LangChain `TextLoader`, `PyPDFLoader`, `Docx2txtLoader`, and `RecursiveCharacterTextSplitter`
- **Testing**: `pytest`

---

## Project Structure

```text
file-processor/
├── app/
│   ├── __init__.py
│   ├── api.py              # Flask API routes
│   ├── config.py           # Environment configuration
│   ├── database.py         # SQLAlchemy models (Customer, CaseRecord, ProcessingJob)
│   ├── email_service.py    # SMTP sender + local outbox fallback
│   ├── exporter.py         # Exports JSONs, emails, and final_report.csv
│   ├── ingestion.py        # LangChain document loaders & RecursiveCharacterTextSplitter
│   ├── job_manager.py      # Background ThreadPoolExecutor job runner
│   ├── llm_client.py       # LangChain LCEL structured output client + local_fallback
│   ├── logger.py           # Logging configuration
│   ├── schemas.py          # Pydantic schemas
│   ├── vector_store.py     # LangChain Chroma vector store & semantic search
│   └── workflow.py         # 3-stage LangChain RunnableParallel RAG orchestrator
├── data/                   # Sample complaint documents (.txt, .docx, .pdf)
├── output/                 # Generated structured_data/, customer_emails/, case_summaries/, final_report.csv
├── tests/                  # Pytest unit & integration tests
├── batch_process.py        # CLI batch processor for data/ folder
├── run.py                  # Flask server entrypoint
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set `OPENAI_API_KEY` or `GEMINI_API_KEY` (optional — if omitted, `LLM_PROVIDER=auto` uses the deterministic `local_fallback` so the system runs completely offline without paid services).

---

## Environment Variable Requirements

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FLASK_HOST` | `0.0.0.0` | Flask bind host |
| `FLASK_PORT` | `8100` | Flask bind port |
| `DATABASE_URL` | `sqlite:///cases.db` | SQLAlchemy database URL |
| `CHROMA_PERSIST_DIR` | `chroma_db` | Local ChromaDB persistence path |
| `LLM_PROVIDER` | `auto` | `auto`, `openai`, `gemini`, `ollama`, or `local_fallback` |
| `OPENAI_API_KEY` | *(empty)* | Required only if using OpenAI |
| `GEMINI_API_KEY` | *(empty)* | Required only if using Gemini |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model for structured extraction/generation |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini embedding model |
| `EMBEDDING_PROVIDER` | `local` | `local`, `openai`, or `gemini` |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum allowed file upload size in MB |
| `DUPLICATE_SIMILARITY_THRESHOLD` | `0.80` | Cosine similarity threshold for duplicate open complaint detection |
| `SMTP_HOST` | *(empty)* | Optional SMTP host (e.g., `smtp-relay.brevo.com`); if empty, emails are saved locally |
| `SMTP_PORT` | `587` | SMTP port |
| `SMTP_USERNAME` / `SMTP_PASSWORD` | *(empty)* | Optional SMTP login and key/password |
| `SMTP_FROM_EMAIL` | `support@company.example.com` | Verified sender email address |

---

## How to Run the Application

### Option 1: Flask API Server (with Background Jobs)

```bash
python run.py
```

**Available Endpoints**:
- `GET /health` — Health check, active LLM provider, and vector chunk count.
- `POST /api/upload` — Upload a `.txt`, `.pdf`, or `.docx` file (`multipart/form-data`, field `file`). Returns `202 Accepted` with `job_id`.
- `POST /api/batch` — Queue all eligible files in `data/` for background processing.
- `GET /api/jobs/<job_id>` — Poll background job status (`queued`, `processing`, `completed`, `failed`).
- `GET /api/cases` — List all processed cases from SQLite.
- `GET /api/cases/<case_id>` — Fetch full extracted details, case summary, and email for a case.
- `POST /api/search` — Semantic vector search (`{"query": "...", "top_k": 5}`).

**Example `curl` workflow**:
```bash
# Upload a file
curl -X POST http://localhost:8100/api/upload -F "file=@data/complaint_001.txt"

# Poll job status
curl http://localhost:8100/api/jobs/<job_id>

# View saved case
curl http://localhost:8100/api/cases/1

# Semantic search
curl -X POST http://localhost:8100/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "duplicate charge annual subscription", "top_k": 3}'
```

### Option 2: CLI Batch Processing

```bash
python batch_process.py --data-dir data
```

### Running Tests

```bash
.venv/bin/pytest -v
```

The test suite covers:
- `.txt`, `.docx`, and `.pdf` ingestion, error handling, and `RecursiveCharacterTextSplitter` chunking
- Flask `POST /api/upload` background job processing, SQLite persistence, and `POST /api/search`
- `400 {"error": "not supported file"}` for unsupported extensions
- `413` rejection for files exceeding the `10 MB` limit
- Duplicate open complaint detection (sends "already registered" email with previous resolution and persists both SQL DB and ChromaDB records)
- Duplicate closed complaint bypass (processed as a normal case)
- Multi-paragraph email template formatting and `.env` `override=True` loading

---

## Sample Inputs & Outputs

Sample input files are included in `data/`:
- `data/complaint_001.txt` (Billing duplicate charge — Escalated)
- `data/complaint_002.txt` (Delivery delay — Resolved)
- `data/complaint_003.docx` (MFA technical support — In Progress)
- `data/complaint_004.pdf` (Damaged espresso machine — Open, Escalation Required)

Running `batch_process.py` generates:
- `output/structured_data/*.json` — Pydantic-validated extracted complaint fields
- `output/customer_emails/*.txt` — Grounded customer response emails
- `output/case_summaries/*.json` — Internal management case summaries
- `output/final_report.csv` — Consolidated CSV report of all processed cases

---

## Key Design Decisions

- **3-Stage Workflow Orchestration**: Extraction, email drafting, and internal case summarization are separated into distinct AI tasks (with email & summary running in parallel) rather than one monolithic prompt.
- **Zero-Paid-Infra Local Execution**: Uses SQLite, ChromaDB, `ThreadPoolExecutor`, and a deterministic `local_fallback` LLM/embedding mode so evaluators can run everything locally without API keys.
- **Grounded Responses**: Prompts and fallback logic strictly use retrieved document context and extracted fields to prevent inventing facts.

## Limitations

- Background jobs use an in-process `ThreadPoolExecutor` rather than a distributed broker (e.g., Celery/Redis), so queued jobs do not survive a server restart.
- The `local_fallback` extractor uses structured/heuristic rules and works best on semi-structured complaint documents; for free-form prose, configure `OPENAI_API_KEY`, `GEMINI_API_KEY`, or a local `ollama` model.
