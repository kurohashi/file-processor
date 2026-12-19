"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=True)


@dataclass(frozen=True)
class Settings:
    """Centralized configuration for the document processor."""

    flask_host: str = "0.0.0.0"
    flask_port: int = 8100
    flask_debug: bool = False
    log_level: str = "INFO"

    base_dir: Path = BASE_DIR
    data_dir: Path = Path("data")
    upload_dir: Path = Path("uploads")
    output_dir: Path = Path("output")
    chroma_persist_dir: Path = Path("chroma_db")
    database_url: str = "sqlite:///cases.db"

    chunk_size: int = 500
    chunk_overlap: int = 100
    vector_top_k: int = 5
    chroma_collection_name: str = "complaint_documents"
    max_upload_size_mb: int = 10
    duplicate_similarity_threshold: float = 0.80

    llm_provider: str = "auto"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    embedding_provider: str = "local"

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = "support@company.example.com"
    smtp_use_tls: bool = True
    send_emails_on_process: bool = True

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
    """Load .env from the repository root and return a fresh Settings instance."""
    load_dotenv(dotenv_path=ENV_FILE, override=True)
    return Settings(
        flask_host=os.getenv("FLASK_HOST", "0.0.0.0"),
        flask_port=int(os.getenv("FLASK_PORT", "8100")),
        flask_debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        base_dir=BASE_DIR,
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        upload_dir=Path(os.getenv("UPLOAD_DIR", "uploads")),
        output_dir=Path(os.getenv("OUTPUT_DIR", "output")),
        chroma_persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", "chroma_db")),
        database_url=os.getenv("DATABASE_URL", "sqlite:///cases.db"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
        vector_top_k=int(os.getenv("VECTOR_TOP_K", "5")),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "complaint_documents"),
        max_upload_size_mb=int(os.getenv("MAX_UPLOAD_SIZE_MB", "10")),
        duplicate_similarity_threshold=float(os.getenv("DUPLICATE_SIMILARITY_THRESHOLD", "0.80")),
        llm_provider=os.getenv("LLM_PROVIDER", "auto").lower(),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "local").lower(),
        smtp_host=os.getenv("SMTP_HOST", ""),
        smtp_port=int(os.getenv("SMTP_PORT", "587")),
        smtp_username=os.getenv("SMTP_USERNAME", ""),
        smtp_password=os.getenv("SMTP_PASSWORD", ""),
        smtp_from_email=os.getenv("SMTP_FROM_EMAIL", "support@company.example.com"),
        smtp_use_tls=os.getenv("SMTP_USE_TLS", "true").lower() == "true",
        send_emails_on_process=os.getenv("SEND_EMAILS_ON_PROCESS", "true").lower() == "true",
    )
