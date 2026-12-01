from __future__ import annotations
from datetime import datetime
from pathlib import Path
import pandas as pd
from fpdf import FPDF
from app.config import settings
from app.database.db import DatabaseManager


class ReportGenerator:
    """Generates downloadable CSV and PDF safety incident reports from SQLite records."""

    def __init__(self, db: DatabaseManager | None = None):
        self.db = db or DatabaseManager()
        self.reports_dir = settings.EVIDENCE_DIR / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def export_csv(self) -> Path:
        """Exports all logged incidents to a timestamped CSV file."""
        incidents = self.db.get_incidents(limit=1000)
        df = pd.DataFrame(incidents)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.reports_dir / f"smartsite_safety_report_{ts}.csv"
        df.to_csv(out_path, index=False)
        return out_path

    def export_pdf(self) -> Path:
        """Generates a structured executive PDF safety summary report."""
        summary = self.db.get_analytics_summary()
        incidents = self.db.get_incidents(limit=50)
        ts_display = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Header
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "SmartSite AI - Construction Safety Incident Report", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, f"Generated: {ts_display}", ln=True)
        pdf.ln(4)

        # Summary KPIs
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "1. Executive Safety Summary", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, f"Total Logged Incidents: {summary['total_incidents']}", ln=True)
        pdf.cell(0, 6, f"PPE Violations: {summary['ppe_violations']}", ln=True)
        pdf.cell(0, 6, f"High / Critical Incidents: {summary['high_priority_incidents']}", ln=True)
        pdf.cell(0, 6, f"Possible Falls Flagged: {summary['possible_falls']}", ln=True)
        pdf.cell(0, 6, f"Pending Human Review: {summary['pending_reviews']}", ln=True)
        pdf.ln(4)

        # Breakdown by Category
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "2. Incidents by Violation Category", ln=True)
        pdf.set_font("Helvetica", "", 10)
        if summary["by_type"]:
            for k, v in summary["by_type"].items():
                pdf.cell(0, 6, f"  - {k}: {v}", ln=True)
        else:
            pdf.cell(0, 6, "  No incidents recorded yet.", ln=True)
        pdf.ln(4)

        # Recent Incident Log
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "3. Recent Incident Log (Human Verification Status)", ln=True)
        pdf.set_font("Helvetica", "", 9)
        for inc in incidents[:20]:
            line = (
                f"#{inc['incident_id']} [{inc['risk_level']}] {inc['incident_type']} | "
                f"Cam: {inc['camera_id']} | Worker #{inc['track_id']} | Status: {inc['review_status']}"
            )
            pdf.cell(0, 6, line, ln=True)

        pdf.ln(6)
        pdf.set_font("Helvetica", "I", 8)
        pdf.multi_cell(
            0,
            5,
            "Disclaimer: SmartSite AI assists human safety officers with automated visual monitoring. "
            "All AI-flagged alerts require human verification prior to operational action.",
        )

        out_path = self.reports_dir / f"smartsite_safety_report_{ts_slug}.pdf"
        pdf.output(str(out_path))
        return out_path


if __name__ == "__main__":
    rg = ReportGenerator()
    csv_file = rg.export_csv()
    pdf_file = rg.export_pdf()
    print("Generated CSV report:", csv_file)
    print("Generated PDF report:", pdf_file)
