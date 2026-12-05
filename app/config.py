"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Centralized configuration for the document processor."""

    flask_host: str = os.getenv("FLASK_HOST", "0.0.0.0")
    flask_port: int = int(os.getenv("FLASK_PORT", "5000"))
    flask_debug: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", "uploads"))
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "output"))
    chroma_persist_dir: Path = Path(os.getenv("CHROMA_PERSIST_DIR", "chroma_db"))
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///cases.db")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    vector_top_k: int = int(os.getenv("VECTOR_TOP_K", "5"))
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "complaint_documents")

    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local").lower()

    smtp_host: str = os.getenv("SMTP_HOST", "")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    smtp_username: str = os.getenv("SMTP_USERNAME", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    smtp_from_email: str = os.getenv("SMTP_FROM_EMAIL", "support@company.example.com")
    smtp_use_tls: bool = os.getenv("SMTP_USE_TLS", "true").lower() == "true"
    send_emails_on_process: bool = os.getenv("SEND_EMAILS_ON_PROCESS", "true").lower() == "true"

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "structured_data").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "customer_emails").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "case_summaries").mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a Settings instance."""
    return Settings()
