# GEMINI.md — Project Context & Developer Guide

## Project Overview

This repository implements a **RAG-Based Document Processor & AI Customer Complaint Workflow** in Python using **Flask**, **LangChain**, **ChromaDB**, **Pydantic v2**, and **SQLAlchemy (SQLite)**.

It fulfills **Project 1 – AI-Powered Document Processing & Business Workflow**:
- Accepts `.txt`, `.pdf`, and `.docx` complaint/query documents via Flask API (`POST /api/upload`, `POST /api/batch`) or CLI (`batch_process.py`).
- Runs background jobs (`ThreadPoolExecutor` + SQL `processing_jobs` table) to ingest, split, and embed document chunks into ChromaDB.
- Uses targeted vector search + a 3-stage LangChain LCEL workflow (`ChatPromptTemplate | chat_model.with_structured_output(...)` and `RunnableParallel`) to:
  1. Extract structured complaint fields (`ExtractedComplaint` Pydantic schema).
  2. Generate a grounded customer response email (`CustomerEmail` Pydantic schema).
  3. Generate an internal management case summary (`CaseSummary` Pydantic schema).
- Persists normalized `Customer`, `CaseRecord`, and `ProcessingJob` records in SQLite (`cases.db`).
- Dispatches customer emails via SMTP (or saves locally to `output/customer_emails/` when `SMTP_HOST` is unset).
- Exports `output/structured_data/`, `output/customer_emails/`, `output/case_summaries/`, and `output/final_report.csv`.

## Architecture & Key Modules

- `app/config.py` — `Settings` dataclass loaded from `.env` via `python-dotenv`.
- `app/schemas.py` — Pydantic v2 schemas: `ExtractedComplaint`, `CustomerEmail`, `CaseSummary`, `ProcessedCaseResult`.
- `app/ingestion.py` — LangChain loaders (`TextLoader`, `PyPDFLoader`, `Docx2txtLoader`) and `RecursiveCharacterTextSplitter`.
- `app/vector_store.py` — `VectorStoreManager` backed by `langchain_chroma.Chroma`, supporting OpenAI, Gemini, local ONNX `all-MiniLM-L6-v2`, and offline `HashingNGramEmbeddings`.
- `app/llm_client.py` — `LLMClient` supporting `ChatOpenAI`, `ChatGoogleGenerativeAI`, `ChatOllama`, and zero-config `local_fallback`.
- `app/workflow.py` — `DocumentWorkflowOrchestrator` coordinating ingestion, RAG retrieval, and `RunnableParallel` generation.
- `app/database.py` — SQLAlchemy 2.x models and `DatabaseManager`.
- `app/email_service.py` — `EmailService` for SMTP delivery or local simulation.
- `app/exporter.py` — `OutputExporter` writing JSON/TXT artifacts and `output/final_report.csv`.
- `app/job_manager.py` — `JobManager` running async background jobs in `ThreadPoolExecutor`.
- `app/api.py` — Flask app factory (`create_app`) and REST endpoints.

## Common Commands

- **Run tests**: `.venv/bin/pytest -v`
- **Run Flask API**: `.venv/bin/python run.py`
- **Run CLI batch processor**: `.venv/bin/python batch_process.py --data-dir data`

## Coding Conventions

- Keep LangChain idioms (`ChatPromptTemplate`, `.with_structured_output()`, `RunnableParallel`, `RecursiveCharacterTextSplitter`, `langchain_chroma.Chroma`) instead of reimplementing SDK wrappers.
- Never invent facts in customer emails or case summaries; all outputs must remain strictly grounded in the retrieved document context.
- Keep `local_fallback` and `HashingNGramEmbeddings` working so the full test suite and batch pipeline run locally with zero external API keys or network access.
- Always run `.venv/bin/pytest -v` after code changes to verify the pipeline end-to-end.
