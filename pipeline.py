"""
pipeline.py
End-to-end orchestrator — runs all 3 agents in sequence.
"""

import logging
import time
import pandas as pd
from dataclasses import dataclass

from agents.protocol_analyzer import ProtocolAnalyzer, ProtocolData
from agents.regulatory_checker import RegulatoryChecker, ComplianceReport
from agents.patient_matcher import PatientMatcher, MatchingResults

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete output of the 3-agent pipeline."""
    protocol: ProtocolData
    compliance: ComplianceReport
    matching: MatchingResults
    duration_seconds: float

    def print_summary(self):
        print("\n" + "="*60)
        print("CLINICAL TRIAL ACCELERATOR — PIPELINE RESULTS")
        print("="*60)

        print("\n📋 AGENT 1 — Protocol Analysis")
        print(self.protocol.summary())

        print("\n✅ AGENT 2 — Regulatory Compliance")
        print(self.compliance.summary())
        if self.compliance.critical_gaps():
            print("\n⚠️  CRITICAL GAPS:")
            for gap in self.compliance.critical_gaps():
                print(f"  • [{gap['guideline']}] {gap['issue']}")
                print(f"    → {gap['recommendation']}")

        print("\n👥 AGENT 3 — Patient Matching")
        print(self.matching.summary())

        print(f"\n⏱  Total pipeline time: {self.duration_seconds:.1f}s")
        print("="*60 + "\n")


class ClinicalTrialPipeline:
    """
    Runs the full 3-agent pipeline:
    1. Protocol Analyzer → extracts structure from PDF
    2. Regulatory Checker → verifies EMA/FDA/ICH compliance
    3. Patient Matcher → scores patient eligibility

    Usage:
        pipeline = ClinicalTrialPipeline()
        result = pipeline.run(
            pdf_path="data/sample_protocol.pdf",
            patients_path="data/synthetic_patients.csv"
        )
        result.print_summary()
    """

    def __init__(self, use_rag: bool = False):
        self.analyzer = ProtocolAnalyzer()
        self.checker = RegulatoryChecker(use_rag=use_rag)
        self.matcher = PatientMatcher()

    def run(
        self,
        pdf_path: str = None,
        pdf_bytes: bytes = None,
        protocol_text: str = None,
        patients: pd.DataFrame | list[dict] = None,
        patients_path: str = None,
    ) -> PipelineResult:
        """
        Execute the full pipeline.

        Args:
            pdf_path: Path to clinical protocol PDF
            pdf_bytes: PDF as bytes (Streamlit upload)
            protocol_text: Raw protocol text (testing)
            patients: Patient DataFrame or list of dicts
            patients_path: Path to CSV of patient profiles

        Returns:
            PipelineResult with all 3 agents' outputs
        """
        start = time.time()

        # --- Agent 1: Protocol Analysis ---
        logger.info("🔬 Agent 1: Analyzing protocol...")
        if pdf_path:
            protocol = self.analyzer.analyze_pdf(pdf_path)
        elif pdf_bytes:
            protocol = self.analyzer.analyze_bytes(pdf_bytes)
        elif protocol_text:
            protocol = self.analyzer.analyze_text(protocol_text)
        else:
            raise ValueError("Provide pdf_path, pdf_bytes, or protocol_text")

        # --- Agent 2: Regulatory Compliance ---
        logger.info("📋 Agent 2: Checking regulatory compliance...")
        compliance = self.checker.check(protocol)

        # --- Agent 3: Patient Matching ---
        logger.info("👥 Agent 3: Matching patients...")
        if patients is None and patients_path:
            patients = pd.read_csv(patients_path)
        elif patients is None:
            logger.warning("No patients provided — skipping matching step")
            from agents.patient_matcher import MatchingResults
            patients_result = MatchingResults()
        
        if patients is not None:
            patients_result = self.matcher.match(protocol, patients)
        
        duration = time.time() - start

        return PipelineResult(
            protocol=protocol,
            compliance=compliance,
            matching=patients_result,
            duration_seconds=duration,
        )


if __name__ == "__main__":
    # Quick demo with synthetic data
    pipeline = ClinicalTrialPipeline(use_rag=False)

    SAMPLE_PROTOCOL = """
    Protocol Title: A Phase II Study of Drug X in Adult Patients with Type 2 Diabetes

    Phase: II
    Sponsor: PharmaCorp Inc.
    Target enrollment: 120 patients

    Primary Endpoint:
    - Change from baseline in HbA1c at 24 weeks

    Secondary Endpoints:
    - Change in fasting plasma glucose at 12 and 24 weeks
    - Proportion of patients achieving HbA1c < 7%

    Inclusion Criteria:
    - Adults aged 18-75 years
    - Diagnosed with Type 2 Diabetes Mellitus for at least 6 months
    - HbA1c between 7.5% and 10.5%
    - BMI between 22 and 40 kg/m²
    - Stable dose of metformin for at least 3 months

    Exclusion Criteria:
    - Type 1 diabetes or LADA
    - Severe renal impairment (eGFR < 30 mL/min)
    - Pregnancy or breastfeeding
    - Active liver disease
    - Recent cardiovascular event (< 6 months)
    - Current use of insulin
    """

    SAMPLE_PATIENTS = pd.DataFrame([
        {"patient_id": "P001", "age": 58, "gender": "Female", "condition": "Type 2 Diabetes",
         "hba1c": 8.2, "bmi": 28.5, "egfr": 75, "current_medications": "Metformin 1000mg",
         "comorbidities": "Hypertension"},
        {"patient_id": "P002", "age": 45, "gender": "Male", "condition": "Type 2 Diabetes",
         "hba1c": 9.8, "bmi": 33.2, "egfr": 85, "current_medications": "Metformin 500mg, Insulin",
         "comorbidities": "None"},
        {"patient_id": "P003", "age": 82, "gender": "Female", "condition": "Type 2 Diabetes",
         "hba1c": 7.8, "bmi": 26.1, "egfr": 25, "current_medications": "Metformin 1000mg",
         "comorbidities": "Chronic Kidney Disease"},
    ])

    result = pipeline.run(protocol_text=SAMPLE_PROTOCOL, patients=SAMPLE_PATIENTS)
    result.print_summary()
