"""Pydantic schemas for structured extraction, email generation, and case summaries."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class ExtractedComplaint(BaseModel):
    """Structured information extracted from a customer complaint document."""

    customer_name: str = Field(
        default="Not Provided",
        description="Full name of the customer as stated in the document.",
    )
    email: str = Field(
        default="Not Provided",
        description="Customer email address as stated in the document.",
    )
    phone_number: str = Field(
        default="Not Provided",
        description="Customer phone number as stated in the document.",
    )
    complaint_category: str = Field(
        default="General Inquiry",
        description="Category of the complaint or query (e.g., Billing, Delivery, Product Defect, Service).",
    )
    issue_description: str = Field(
        ...,
        description="Clear description of the customer's issue or query based strictly on the document.",
    )
    resolution_provided: str = Field(
        default="Pending",
        description="Resolution or action already provided, or 'Pending' if none is stated.",
    )
    complaint: Literal["Yes", "No"] = Field(
        default="Yes",
        description="Whether the document represents a complaint ('Yes' or 'No').",
    )
    escalation_required: Literal["Yes", "No"] = Field(
        default="No",
        description="Whether escalation is required ('Yes' or 'No').",
    )
    supporting_document_available: Literal["Yes", "No"] = Field(
        default="No",
        description="Whether supporting documents/attachments/receipts are mentioned as available ('Yes' or 'No').",
    )
    overall_case_status: str = Field(
        default="Open",
        description="Overall case status (e.g., Open, In Progress, Escalated, Resolved, Closed).",
    )


class CustomerEmail(BaseModel):
    """Professional customer response email grounded in the source document."""

    recipient_email: str = Field(..., description="Customer email address.")
    subject: str = Field(..., description="Concise, professional email subject line.")
    body: str = Field(
        ...,
        description=(
            "Well-formatted multi-paragraph email body using literal newline characters (\\n\\n "
            "between paragraphs). Must include: greeting on its own line, brief opening, "
            "'Issue Summary:' section, 'Current Status & Resolution:' bullet list, polite closing, "
            "and 'Sincerely,\\nCustomer Support Team' sign-off. Never collapse into a single paragraph."
        ),
    )


class CaseSummary(BaseModel):
    """Internal management case summary for operational tracking."""

    case_overview: str = Field(..., description="Brief high-level summary of the case.")
    key_issue: str = Field(..., description="Core problem or customer concern.")
    action_taken: str = Field(..., description="Actions already taken as documented.")
    current_status: str = Field(..., description="Current status of the case.")
    recommended_next_action: str = Field(..., description="Recommended next operational step.")


class ProcessedCaseResult(BaseModel):
    """Combined output of the 3-stage document processing workflow."""

    document_id: str
    filename: str
    chunk_count: int
    extracted_data: ExtractedComplaint
    customer_email: CustomerEmail
    case_summary: CaseSummary
    email_delivery_status: str = "not_sent"
    case_db_id: Optional[int] = None
    is_duplicate: bool = False
    duplicate_of_case_id: Optional[int] = None
    similarity_score: Optional[float] = None
