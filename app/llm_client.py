"""LLM provider abstraction supporting OpenAI, Gemini, Ollama, and a deterministic local fallback."""

import json
import logging
import re
from typing import Type, TypeVar

import requests
from pydantic import BaseModel

from app.config import Settings
from app.schemas import CaseSummary, CustomerEmail, ExtractedComplaint

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Unified interface for structured LLM generation across multiple providers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = self._resolve_provider()
        logger.info("LLMClient initialized with provider=%s", self.provider)

    def _resolve_provider(self) -> str:
        configured = self.settings.llm_provider
        if configured != "auto":
            return configured
        if self.settings.openai_api_key:
            return "openai"
        if self.settings.gemini_api_key:
            return "gemini"
        return "local_fallback"

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
    ) -> T:
        """Generate a Pydantic-validated structured response from the configured LLM."""
        if self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt, response_model)
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, response_model)
        if self.provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt, response_model)
        raise RuntimeError(f"generate_structured called for non-API provider '{self.provider}'")

    def _call_openai(self, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        completion = client.beta.chat.completions.parse(
            model=self.settings.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_model,
            temperature=0.1,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI returned empty parsed response")
        return parsed

    def _call_gemini(self, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)
        response = client.models.generate_content(
            model=self.settings.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=response_model,
                temperature=0.1,
            ),
        )
        return response_model.model_validate_json(response.text)

    def _call_ollama(self, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        full_prompt = (
            f"{user_prompt}\n\nRespond ONLY with valid JSON matching this schema:\n{schema_json}"
        )
        resp = requests.post(
            f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": self.settings.ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": full_prompt},
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=120,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return response_model.model_validate_json(content)

    # ------------------------------------------------------------------
    # High-level 3-stage AI tasks
    # ------------------------------------------------------------------

    def extract_complaint_details(self, retrieved_context: str) -> ExtractedComplaint:
        """Task 1: Extract structured complaint fields from vector-retrieved context."""
        if self.provider == "local_fallback":
            return _fallback_extract_complaint(retrieved_context)

        system_prompt = (
            "You are a precise customer complaint data extraction assistant. "
            "Extract the requested fields strictly from the provided document context. "
            "Do NOT invent or assume any information not present in the context. "
            "If a field is missing, use 'Not Provided' for contact fields or 'Pending' for resolution."
        )
        user_prompt = (
            "Extract the structured complaint details from the following retrieved document excerpts:\n\n"
            f"---\n{retrieved_context}\n---"
        )
        return self.generate_structured(system_prompt, user_prompt, ExtractedComplaint)

    def generate_customer_email(
        self, retrieved_context: str, extracted: ExtractedComplaint
    ) -> CustomerEmail:
        """Task 2: Generate a professional customer response email grounded in the source."""
        if self.provider == "local_fallback":
            return _fallback_generate_email(extracted)

        system_prompt = (
            "You are a professional customer support representative. "
            "Write a polite, clear response email to the customer based ONLY on the extracted case data "
            "and source excerpts. Address the customer appropriately, summarize their issue, and mention "
            "the resolution or current status. Do NOT invent dates, refund amounts, policy promises, "
            "or facts not present in the source document."
        )
        user_prompt = (
            f"Extracted Case Data:\n{extracted.model_dump_json(indent=2)}\n\n"
            f"Source Excerpts:\n{retrieved_context}\n\n"
            "Generate the customer response email."
        )
        return self.generate_structured(system_prompt, user_prompt, CustomerEmail)

    def generate_case_summary(
        self, retrieved_context: str, extracted: ExtractedComplaint
    ) -> CaseSummary:
        """Task 3: Generate a concise internal management case summary."""
        if self.provider == "local_fallback":
            return _fallback_generate_summary(extracted)

        system_prompt = (
            "You are an operations analyst preparing an internal management case summary. "
            "Be concise, objective, and strictly grounded in the provided document and extracted data."
        )
        user_prompt = (
            f"Extracted Case Data:\n{extracted.model_dump_json(indent=2)}\n\n"
            f"Source Excerpts:\n{retrieved_context}\n\n"
            "Generate the internal management case summary."
        )
        return self.generate_structured(system_prompt, user_prompt, CaseSummary)


# ----------------------------------------------------------------------
# Deterministic, grounded local fallback (zero external API keys needed)
# ----------------------------------------------------------------------


def _extract_field(text: str, labels: list[str]) -> str:
    """Extract a labeled field value from key:value style or prose text."""
    for label in labels:
        pattern = rf"(?im)^\s*(?:[-*•]\s*)?{re.escape(label)}\s*[:\-]\s*(.+)$"
        match = re.search(pattern, text)
        if match:
            val = match.group(1).strip()
            if val:
                return val
    return ""


def _fallback_extract_complaint(context: str) -> ExtractedComplaint:
    """Rule-based grounded extraction used when no external LLM API key is configured."""
    customer_name = _extract_field(
        context, ["Customer Name", "Name", "Client Name", "Complainant"]
    ) or "Not Provided"

    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", context)
    email = email_match.group(0) if email_match else "Not Provided"

    phone = _extract_field(context, ["Phone Number", "Phone", "Contact Number", "Mobile", "Tel"])
    if not phone:
        phone_match = re.search(r"(?:\+?\d[\d\s\-()]{7,}\d)", context)
        phone = phone_match.group(0).strip() if phone_match else "Not Provided"

    category = _extract_field(
        context, ["Complaint Category", "Category", "Issue Type", "Product/Service", "Department"]
    )
    if not category:
        lower = context.lower()
        if any(w in lower for w in ("charge", "invoice", "billing", "refund", "payment")):
            category = "Billing & Payments"
        elif any(w in lower for w in ("delivery", "shipping", "late", "package", "courier")):
            category = "Delivery & Logistics"
        elif any(w in lower for w in ("login", "password", "bug", "error", "outage", "app")):
            category = "Technical Support"
        elif any(w in lower for w in ("defective", "damaged", "broken", "quality", "warranty")):
            category = "Product Quality"
        else:
            category = "Customer Service"

    issue_desc = _extract_field(
        context, ["Issue Description", "Complaint Description", "Issue Details", "Description", "Issue"]
    )
    if not issue_desc:
        # Take first substantial non-header sentence/paragraph from context
        lines = [ln.strip() for ln in context.splitlines() if len(ln.strip()) > 30]
        issue_desc = lines[0][:300] if lines else context[:300].strip()

    resolution = _extract_field(
        context, ["Resolution Provided", "Resolution", "Action Taken", "Response"]
    ) or "Pending"

    complaint_raw = _extract_field(context, ["Complaint"])
    if complaint_raw.lower() in {"no", "false", "n"}:
        complaint_flag = "No"
    elif complaint_raw.lower() in {"yes", "true", "y"}:
        complaint_flag = "Yes"
    else:
        complaint_flag = "No" if "general inquiry" in context.lower() and "complaint" not in context.lower() else "Yes"

    esc_raw = _extract_field(context, ["Escalation Required", "Escalation", "Escalated"])
    if esc_raw.lower().startswith("yes") or "escalat" in esc_raw.lower() or re.search(
        r"\b(escalate|escalation required|supervisor|legal|urgent)\b", context.lower()
    ):
        escalation_flag = "No" if esc_raw.lower() in {"no", "none", "not required"} else "Yes"
    else:
        escalation_flag = "No"

    supp_raw = _extract_field(
        context, ["Supporting Document Available", "Supporting Document", "Supporting Information", "Attachments"]
    )
    if supp_raw.lower() in {"no", "none", "not available"}:
        supporting_flag = "No"
    elif supp_raw.lower().startswith("yes") or any(
        w in context.lower() for w in ("receipt", "screenshot", "invoice attached", "attachment", "photo", "supporting document")
    ):
        supporting_flag = "Yes"
    else:
        supporting_flag = "No"

    status = _extract_field(context, ["Overall Case Status", "Case Status", "Status"])
    if not status:
        if escalation_flag == "Yes":
            status = "Escalated"
        elif resolution != "Pending" and any(w in resolution.lower() for w in ("resolved", "refunded", "replaced", "completed")):
            status = "Resolved"
        else:
            status = "In Progress" if resolution != "Pending" else "Open"

    return ExtractedComplaint(
        customer_name=customer_name,
        email=email,
        phone_number=phone,
        complaint_category=category,
        issue_description=issue_desc,
        resolution_provided=resolution,
        complaint=complaint_flag,  # type: ignore[arg-type]
        escalation_required=escalation_flag,  # type: ignore[arg-type]
        supporting_document_available=supporting_flag,  # type: ignore[arg-type]
        overall_case_status=status,
    )


def _fallback_generate_email(extracted: ExtractedComplaint) -> CustomerEmail:
    greeting_name = (
        extracted.customer_name
        if extracted.customer_name and extracted.customer_name != "Not Provided"
        else "Valued Customer"
    )
    subject = f"Update on Your {extracted.complaint_category} Case (Status: {extracted.overall_case_status})"
    body = (
        f"Dear {greeting_name},\n\n"
        f"Thank you for contacting us regarding your {extracted.complaint_category.lower()} case.\n\n"
        f"Issue Summary:\n{extracted.issue_description}\n\n"
        f"Current Status & Resolution:\n"
        f"- Case Status: {extracted.overall_case_status}\n"
        f"- Resolution Provided: {extracted.resolution_provided}\n\n"
    )
    if extracted.escalation_required == "Yes":
        body += "Your case has been flagged for escalation to our specialist team for further review.\n\n"
    body += (
        "If you have any additional details to share, please reply to this email.\n\n"
        "Sincerely,\nCustomer Support Team"
    )
    return CustomerEmail(
        recipient_email=extracted.email,
        subject=subject,
        body=body,
    )


def _fallback_generate_summary(extracted: ExtractedComplaint) -> CaseSummary:
    next_action = (
        "Escalate to senior support/specialist team for immediate follow-up."
        if extracted.escalation_required == "Yes"
        else (
            "Confirm customer satisfaction and close ticket."
            if extracted.overall_case_status.lower() == "resolved"
            else "Assign to support agent to complete resolution and update customer."
        )
    )
    return CaseSummary(
        case_overview=(
            f"{extracted.complaint_category} case for {extracted.customer_name} "
            f"(Complaint: {extracted.complaint}, Supporting Docs: {extracted.supporting_document_available})."
        ),
        key_issue=extracted.issue_description,
        action_taken=extracted.resolution_provided,
        current_status=extracted.overall_case_status,
        recommended_next_action=next_action,
    )
