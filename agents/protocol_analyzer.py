"""
agents/protocol_analyzer.py
Agent 1 — Extracts structured data from a clinical protocol PDF.

Input : raw text from a clinical protocol
Output: structured JSON with criteria, endpoints, phase, etc.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from utils.bedrock_client import bedrock
from utils.pdf_parser import extract_text_from_pdf, extract_text_from_string, chunk_text

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a clinical trial protocol analyst with deep expertise in ICH E6 GCP guidelines.
Your role is to extract structured information from clinical protocol documents.
Always respond with valid JSON only. No markdown, no explanation outside the JSON."""

EXTRACTION_PROMPT = """Extract the following information from this clinical protocol text and return a JSON object.

Protocol text:
{text}

Return a JSON with exactly this structure:
{{
  "trial_title": "string",
  "nct_id": "string or null",
  "phase": "PHASE1 | PHASE2 | PHASE3 | PHASE4 | null",
  "therapeutic_area": "string",
  "primary_endpoints": ["list of primary endpoints"],
  "secondary_endpoints": ["list of secondary endpoints"],
  "inclusion_criteria": ["list of inclusion criteria"],
  "exclusion_criteria": ["list of exclusion criteria"],
  "target_population": {{
    "min_age": "string or null",
    "max_age": "string or null",
    "gender": "ALL | MALE | FEMALE",
    "conditions": ["list of required medical conditions"]
  }},
  "sample_size": "integer or null",
  "duration_weeks": "integer or null",
  "sponsor": "string or null",
  "confidence_score": "float between 0 and 1 — your confidence in the extraction"
}}

If a field is not found in the text, use null for strings and [] for lists."""


@dataclass
class ProtocolData:
    """Structured output from protocol analysis."""
    trial_title: str = ""
    nct_id: str = None
    phase: str = None
    therapeutic_area: str = ""
    primary_endpoints: list = field(default_factory=list)
    secondary_endpoints: list = field(default_factory=list)
    inclusion_criteria: list = field(default_factory=list)
    exclusion_criteria: list = field(default_factory=list)
    target_population: dict = field(default_factory=dict)
    sample_size: int = None
    duration_weeks: int = None
    sponsor: str = None
    confidence_score: float = 0.0
    raw_text_length: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"Trial: {self.trial_title}\n"
            f"Phase: {self.phase} | Area: {self.therapeutic_area}\n"
            f"Inclusion criteria: {len(self.inclusion_criteria)}\n"
            f"Exclusion criteria: {len(self.exclusion_criteria)}\n"
            f"Sample size: {self.sample_size} | Duration: {self.duration_weeks} weeks\n"
            f"Confidence: {self.confidence_score:.0%}"
        )


class ProtocolAnalyzer:
    """
    Agent 1: Reads a clinical protocol PDF and extracts structured data.

    Usage:
        analyzer = ProtocolAnalyzer()
        result = analyzer.analyze_pdf("path/to/protocol.pdf")
        print(result.summary())
    """

    def analyze_pdf(self, pdf_path: str) -> ProtocolData:
        """Analyze a protocol from a file path."""
        logger.info(f"Analyzing protocol: {pdf_path}")
        raw_text = extract_text_from_pdf(pdf_path)
        return self._analyze_text(raw_text)

    def analyze_bytes(self, pdf_bytes: bytes) -> ProtocolData:
        """Analyze a protocol from bytes (Streamlit upload)."""
        raw_text = extract_text_from_string(pdf_bytes)
        return self._analyze_text(raw_text)

    def analyze_text(self, text: str) -> ProtocolData:
        """Analyze a protocol from raw text."""
        return self._analyze_text(text)

    def _analyze_text(self, raw_text: str) -> ProtocolData:
        """Core extraction logic — handles chunking for long documents."""
        chunks = chunk_text(raw_text, max_chars=12000)
        logger.info(f"Processing {len(chunks)} chunk(s)")

        if len(chunks) == 1:
            return self._extract_from_chunk(chunks[0], len(raw_text))

        # For multi-chunk docs: extract from first 2 chunks then merge
        results = []
        for chunk in chunks[:2]:
            result = self._extract_from_chunk(chunk, len(raw_text))
            results.append(result)

        return self._merge_results(results, len(raw_text))

    def _extract_from_chunk(self, text: str, total_length: int) -> ProtocolData:
        """Run extraction on a single text chunk."""
        prompt = EXTRACTION_PROMPT.format(text=text)
        response = bedrock.invoke(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=2048,
            temperature=0.0,
        )

        try:
            # Clean response in case of residual markdown
            clean = response.strip().lstrip("```json").rstrip("```").strip()
            data = json.loads(clean)
            result = ProtocolData(**{k: data.get(k) for k in ProtocolData.__dataclass_fields__
                                     if k not in ("raw_text_length",)})
            result.raw_text_length = total_length
            return result
        except (json.JSONDecodeError, TypeError) as e:
            logger.error(f"Failed to parse extraction response: {e}\nResponse: {response[:200]}")
            return ProtocolData(raw_text_length=total_length)

    def _merge_results(self, results: list[ProtocolData], total_length: int) -> ProtocolData:
        """Merge extractions from multiple chunks — first non-empty value wins."""
        merged = ProtocolData(raw_text_length=total_length)
        for r in results:
            if not merged.trial_title and r.trial_title:
                merged.trial_title = r.trial_title
            if not merged.phase and r.phase:
                merged.phase = r.phase
            if not merged.therapeutic_area and r.therapeutic_area:
                merged.therapeutic_area = r.therapeutic_area
            merged.inclusion_criteria += [c for c in r.inclusion_criteria
                                          if c not in merged.inclusion_criteria]
            merged.exclusion_criteria += [c for c in r.exclusion_criteria
                                          if c not in merged.exclusion_criteria]
            merged.primary_endpoints += [e for e in r.primary_endpoints
                                         if e not in merged.primary_endpoints]
            if not merged.sample_size and r.sample_size:
                merged.sample_size = r.sample_size
            if not merged.sponsor and r.sponsor:
                merged.sponsor = r.sponsor
            if not merged.target_population and r.target_population:
                merged.target_population = r.target_population

        merged.confidence_score = sum(r.confidence_score for r in results) / len(results)
        return merged
