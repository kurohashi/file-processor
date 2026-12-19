"""SQLAlchemy database models and persistence manager for customers, cases, and jobs."""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.schemas import ProcessedCaseResult

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy models."""


class Customer(Base):
    """Customer contact record."""

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    phone_number: Mapped[str] = mapped_column(String(64), nullable=False, default="Not Provided")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    cases: Mapped[List["CaseRecord"]] = relationship("CaseRecord", back_populates="customer")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "phone_number": self.phone_number,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class CaseRecord(Base):
    """Extracted complaint details, internal case summary, and email status."""

    __tablename__ = "cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), nullable=False)

    # Structured extraction fields
    complaint_category: Mapped[str] = mapped_column(String(128), nullable=False)
    issue_description: Mapped[str] = mapped_column(Text, nullable=False)
    resolution_provided: Mapped[str] = mapped_column(Text, nullable=False)
    complaint: Mapped[str] = mapped_column(String(10), nullable=False)
    escalation_required: Mapped[str] = mapped_column(String(10), nullable=False)
    supporting_document_available: Mapped[str] = mapped_column(String(10), nullable=False)
    overall_case_status: Mapped[str] = mapped_column(String(64), nullable=False)

    # Management case summary fields
    case_overview: Mapped[str] = mapped_column(Text, nullable=False)
    key_issue: Mapped[str] = mapped_column(Text, nullable=False)
    action_taken: Mapped[str] = mapped_column(Text, nullable=False)
    current_status: Mapped[str] = mapped_column(String(64), nullable=False)
    recommended_next_action: Mapped[str] = mapped_column(Text, nullable=False)

    # Email metadata
    email_subject: Mapped[str] = mapped_column(String(512), nullable=False)
    email_body: Mapped[str] = mapped_column(Text, nullable=False)
    email_delivery_status: Mapped[str] = mapped_column(String(64), nullable=False, default="not_sent")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    customer: Mapped["Customer"] = relationship("Customer", back_populates="cases")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "filename": self.filename,
            "customer": self.customer.to_dict() if self.customer else None,
            "extracted_data": {
                "customer_name": self.customer.name if self.customer else "Not Provided",
                "email": self.customer.email if self.customer else "Not Provided",
                "phone_number": self.customer.phone_number if self.customer else "Not Provided",
                "complaint_category": self.complaint_category,
                "issue_description": self.issue_description,
                "resolution_provided": self.resolution_provided,
                "complaint": self.complaint,
                "escalation_required": self.escalation_required,
                "supporting_document_available": self.supporting_document_available,
                "overall_case_status": self.overall_case_status,
            },
            "case_summary": {
                "case_overview": self.case_overview,
                "key_issue": self.key_issue,
                "action_taken": self.action_taken,
                "current_status": self.current_status,
                "recommended_next_action": self.recommended_next_action,
            },
            "customer_email": {
                "recipient_email": self.customer.email if self.customer else "Not Provided",
                "subject": self.email_subject,
                "body": self.email_body,
                "delivery_status": self.email_delivery_status,
            },
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ProcessingJob(Base):
    """Tracks asynchronous background document processing jobs."""

    __tablename__ = "processing_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    document_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    case_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "filename": self.filename,
            "document_id": self.document_id,
            "case_id": self.case_id,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class DatabaseManager:
    """Thread-safe SQLAlchemy session and persistence manager."""

    def __init__(self, database_url: str) -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def _get_or_create_customer(
        self, session: Session, name: str, email: str, phone: str
    ) -> Customer:
        if email and email != "Not Provided":
            existing = session.query(Customer).filter(Customer.email == email).first()
            if existing:
                if name != "Not Provided":
                    existing.name = name
                if phone != "Not Provided":
                    existing.phone_number = phone
                return existing

        customer = Customer(name=name, email=email, phone_number=phone)
        session.add(customer)
        session.flush()
        return customer

    def save_case_result(self, result: ProcessedCaseResult) -> int:
        """Persist extracted case, customer, summary, and email metadata to SQL DB."""
        with self.SessionLocal() as session:
            ext = result.extracted_data
            summ = result.case_summary
            mail = result.customer_email

            customer = self._get_or_create_customer(
                session, ext.customer_name, ext.email, ext.phone_number
            )

            case = CaseRecord(
                document_id=result.document_id,
                filename=result.filename,
                customer_id=customer.id,
                complaint_category=ext.complaint_category,
                issue_description=ext.issue_description,
                resolution_provided=ext.resolution_provided,
                complaint=ext.complaint,
                escalation_required=ext.escalation_required,
                supporting_document_available=ext.supporting_document_available,
                overall_case_status=ext.overall_case_status,
                case_overview=summ.case_overview,
                key_issue=summ.key_issue,
                action_taken=summ.action_taken,
                current_status=summ.current_status,
                recommended_next_action=summ.recommended_next_action,
                email_subject=mail.subject,
                email_body=mail.body,
                email_delivery_status=result.email_delivery_status,
            )
            session.add(case)
            session.commit()
            session.refresh(case)
            logger.info("Saved case id=%d for document_id=%s", case.id, result.document_id)
            return case.id

    def get_case(self, case_id: int) -> Optional[Dict[str, Any]]:
        with self.SessionLocal() as session:
            case = session.query(CaseRecord).filter(CaseRecord.id == case_id).first()
            return case.to_dict() if case else None

    def get_case_by_document_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a stored case record by its vector-store document_id."""
        with self.SessionLocal() as session:
            case = session.query(CaseRecord).filter(CaseRecord.document_id == document_id).first()
            return case.to_dict() if case else None

    def list_cases(self) -> List[Dict[str, Any]]:
        with self.SessionLocal() as session:
            cases = session.query(CaseRecord).order_by(CaseRecord.id.desc()).all()
            return [c.to_dict() for c in cases]

    def create_job(self, job_id: str, filename: str, document_id: str) -> Dict[str, Any]:
        with self.SessionLocal() as session:
            job = ProcessingJob(
                job_id=job_id,
                status="queued",
                filename=filename,
                document_id=document_id,
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            return job.to_dict()

    def update_job(
        self,
        job_id: str,
        status: str,
        case_id: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self.SessionLocal() as session:
            job = session.query(ProcessingJob).filter(ProcessingJob.job_id == job_id).first()
            if not job:
                return
            job.status = status
            if case_id is not None:
                job.case_id = case_id
            if error_message is not None:
                job.error_message = error_message
            job.updated_at = _utcnow()
            session.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.SessionLocal() as session:
            job = session.query(ProcessingJob).filter(ProcessingJob.job_id == job_id).first()
            return job.to_dict() if job else None
