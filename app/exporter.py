"""Output exporter for structured JSON, customer emails, case summaries, and final_report.csv."""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from app.config import Settings
from app.schemas import ProcessedCaseResult

logger = logging.getLogger(__name__)


class OutputExporter:
    """Exports processed case artifacts to the output/ directory structure."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    def export_case(self, result: ProcessedCaseResult) -> Dict[str, str]:
        """Write structured_data, customer_emails, and case_summaries files for a single case."""
        stem = f"{Path(result.filename).stem}_{result.document_id}"

        structured_path = self.settings.output_dir / "structured_data" / f"{stem}.json"
        email_path = self.settings.output_dir / "customer_emails" / f"{stem}.txt"
        summary_path = self.settings.output_dir / "case_summaries" / f"{stem}.json"

        structured_path.write_text(
            json.dumps(result.extracted_data.model_dump(), indent=2),
            encoding="utf-8",
        )

        email_content = (
            f"To: {result.customer_email.recipient_email}\n"
            f"Subject: {result.customer_email.subject}\n"
            f"Delivery Status: {result.email_delivery_status}\n"
            f"{'-' * 60}\n"
            f"{result.customer_email.body}\n"
        )
        email_path.write_text(email_content, encoding="utf-8")

        summary_path.write_text(
            json.dumps(result.case_summary.model_dump(), indent=2),
            encoding="utf-8",
        )

        logger.info("Exported artifacts for document_id=%s", result.document_id)
        return {
            "structured_data": str(structured_path),
            "customer_email": str(email_path),
            "case_summary": str(summary_path),
        }

    def export_final_report(self, cases: List[Dict[str, Any]]) -> Path:
        """Write a consolidated final_report.csv from all stored case records."""
        report_path = self.settings.output_dir / "final_report.csv"
        fieldnames = [
            "case_id",
            "document_id",
            "filename",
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
        ]

        with report_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for c in cases:
                ext = c.get("extracted_data", {})
                summ = c.get("case_summary", {})
                mail = c.get("customer_email", {})
                writer.writerow(
                    {
                        "case_id": c.get("id"),
                        "document_id": c.get("document_id"),
                        "filename": c.get("filename"),
                        "customer_name": ext.get("customer_name"),
                        "email": ext.get("email"),
                        "phone_number": ext.get("phone_number"),
                        "complaint_category": ext.get("complaint_category"),
                        "issue_description": ext.get("issue_description"),
                        "resolution_provided": ext.get("resolution_provided"),
                        "complaint": ext.get("complaint"),
                        "escalation_required": ext.get("escalation_required"),
                        "supporting_document_available": ext.get("supporting_document_available"),
                        "overall_case_status": ext.get("overall_case_status"),
                        "case_overview": summ.get("case_overview"),
                        "key_issue": summ.get("key_issue"),
                        "action_taken": summ.get("action_taken"),
                        "current_status": summ.get("current_status"),
                        "recommended_next_action": summ.get("recommended_next_action"),
                        "email_delivery_status": mail.get("delivery_status"),
                    }
                )

        logger.info("Updated consolidated report at %s (%d rows)", report_path, len(cases))
        return report_path
