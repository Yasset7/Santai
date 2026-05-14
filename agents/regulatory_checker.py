"""
agents/regulatory_checker.py
Agent 2 — Checks protocol compliance against EMA / FDA / ICH guidelines.

Input : ProtocolData from Agent 1
Output: Compliance report with gaps and recommendations
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from agents.protocol_analyzer import ProtocolData
from utils.bedrock_client import bedrock

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior regulatory affairs specialist with 15 years of experience 
in clinical trial submissions to EMA and FDA. You have deep knowledge of:
- ICH E6 (R2) Good Clinical Practice guidelines
- ICH E8 General Considerations for Clinical Studies
- FDA 21 CFR Part 312 (IND regulations)
- EMA Clinical Trial Regulation (EU) 536/2014

Always respond with valid JSON only. Be precise, actionable, and reference specific guideline sections."""

COMPLIANCE_PROMPT = """Review this clinical trial protocol for regulatory compliance.

Protocol data:
{protocol_json}

Evaluate compliance with EMA, FDA, and ICH guidelines. Return a JSON with this structure:
{{
  "overall_compliance_score": "float 0-1",
  "overall_status": "COMPLIANT | MINOR_GAPS | MAJOR_GAPS | NON_COMPLIANT",
  "gaps": [
    {{
      "severity": "CRITICAL | MAJOR | MINOR",
      "area": "string (e.g. Informed Consent, Endpoints, Eligibility)",
      "guideline": "string (e.g. ICH E6 Section 4.8, FDA 21 CFR 312.23)",
      "issue": "string — what is missing or non-compliant",
      "recommendation": "string — specific action to fix this gap"
    }}
  ],
  "strengths": ["list of compliant elements"],
  "submission_readiness": {{
    "ema_ready": "boolean",
    "fda_ready": "boolean",
    "estimated_fix_time_days": "integer"
  }},
  "next_steps": ["ordered list of actions before submission"]
}}"""


@dataclass
class ComplianceGap:
    severity: str  # CRITICAL | MAJOR | MINOR
    area: str
    guideline: str
    issue: str
    recommendation: str


@dataclass
class ComplianceReport:
    """Structured output from regulatory compliance check."""
    overall_compliance_score: float = 0.0
    overall_status: str = "UNKNOWN"
    gaps: list = field(default_factory=list)
    strengths: list = field(default_factory=list)
    submission_readiness: dict = field(default_factory=dict)
    next_steps: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def critical_gaps(self) -> list:
        return [g for g in self.gaps if g.get("severity") == "CRITICAL"]

    def major_gaps(self) -> list:
        return [g for g in self.gaps if g.get("severity") == "MAJOR"]

    def summary(self) -> str:
        critical = len(self.critical_gaps())
        major = len(self.major_gaps())
        minor = len(self.gaps) - critical - major
        return (
            f"Compliance Score: {self.overall_compliance_score:.0%} — {self.overall_status}\n"
            f"Gaps: {critical} critical | {major} major | {minor} minor\n"
            f"EMA ready: {self.submission_readiness.get('ema_ready', False)} | "
            f"FDA ready: {self.submission_readiness.get('fda_ready', False)}\n"
            f"Est. fix time: {self.submission_readiness.get('estimated_fix_time_days', '?')} days"
        )


class RegulatoryChecker:
    """
    Agent 2: Checks a protocol against EMA/FDA/ICH guidelines.

    Optionally uses a Bedrock Knowledge Base loaded with regulatory documents
    for RAG-augmented compliance checking.

    Usage:
        checker = RegulatoryChecker()
        report = checker.check(protocol_data)
        print(report.summary())
    """

    def __init__(self, use_rag: bool = True):
        self.use_rag = use_rag

    def check(self, protocol: ProtocolData) -> ComplianceReport:
        """
        Run compliance check on extracted protocol data.

        Args:
            protocol: ProtocolData from Agent 1

        Returns:
            ComplianceReport with gaps and recommendations
        """
        logger.info(f"Running compliance check for: {protocol.trial_title}")

        # Optional RAG: retrieve relevant guideline sections
        context = ""
        if self.use_rag:
            context = self._retrieve_guidelines(protocol)

        prompt = COMPLIANCE_PROMPT.format(
            protocol_json=json.dumps(protocol.to_dict(), indent=2)
        )
        if context:
            prompt += f"\n\nRelevant regulatory guideline excerpts:\n{context}"

        response = bedrock.invoke(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=3000,
            temperature=0.0,
        )

        return self._parse_response(response)

    def _retrieve_guidelines(self, protocol: ProtocolData) -> str:
        """Retrieve relevant guideline chunks from Bedrock Knowledge Base."""
        queries = [
            f"eligibility criteria clinical trial {protocol.therapeutic_area}",
            f"primary endpoint requirements {protocol.phase}",
            "informed consent requirements ICH E6",
        ]
        all_chunks = []
        for query in queries:
            chunks = bedrock.retrieve_from_kb(query, n_results=2)
            for chunk in chunks:
                if chunk["score"] > 0.5:
                    all_chunks.append(chunk["text"])

        return "\n---\n".join(all_chunks[:4]) if all_chunks else ""

    def _parse_response(self, response: str) -> ComplianceReport:
        """Parse LLM JSON response into ComplianceReport."""
        try:
            clean = response.strip().lstrip("```json").rstrip("```").strip()
            data = json.loads(clean)
            report = ComplianceReport(
                overall_compliance_score=float(data.get("overall_compliance_score", 0)),
                overall_status=data.get("overall_status", "UNKNOWN"),
                gaps=data.get("gaps", []),
                strengths=data.get("strengths", []),
                submission_readiness=data.get("submission_readiness", {}),
                next_steps=data.get("next_steps", []),
            )
            logger.info(f"Compliance check complete: {report.overall_status} "
                        f"({len(report.gaps)} gaps)")
            return report
        except (json.JSONDecodeError, TypeError) as e:
            logger.error(f"Failed to parse compliance response: {e}")
            return ComplianceReport(
                overall_status="ERROR",
                next_steps=["Retry compliance check — parsing error occurred"]
            )
