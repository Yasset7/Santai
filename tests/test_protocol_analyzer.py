"""
tests/test_protocol_analyzer.py
Unit tests for Agent 1 — Protocol Analyzer.
Uses mocks to avoid real AWS calls during testing.
"""

import json
import pytest
from unittest.mock import MagicMock, patch
from agents.protocol_analyzer import ProtocolAnalyzer, ProtocolData


MOCK_LLM_RESPONSE = json.dumps({
    "trial_title": "Phase II Study of Drug X in Type 2 Diabetes",
    "nct_id": "NCT12345678",
    "phase": "PHASE2",
    "therapeutic_area": "Endocrinology",
    "primary_endpoints": ["Change from baseline in HbA1c at 24 weeks"],
    "secondary_endpoints": ["Change in fasting plasma glucose"],
    "inclusion_criteria": [
        "Adults aged 18-75 years",
        "Type 2 Diabetes Mellitus for ≥ 6 months",
        "HbA1c between 7.5% and 10.5%",
    ],
    "exclusion_criteria": [
        "Type 1 diabetes",
        "Severe renal impairment (eGFR < 30)",
        "Pregnancy",
    ],
    "target_population": {
        "min_age": "18 years",
        "max_age": "75 years",
        "gender": "ALL",
        "conditions": ["Type 2 Diabetes Mellitus"],
    },
    "sample_size": 120,
    "duration_weeks": 24,
    "sponsor": "PharmaCorp Inc.",
    "confidence_score": 0.92,
})

SAMPLE_TEXT = """
Phase II Study of Drug X in Type 2 Diabetes
Sponsor: PharmaCorp Inc.
Inclusion: Adults 18-75, HbA1c 7.5-10.5%, Type 2 DM ≥ 6 months
Exclusion: Type 1 DM, eGFR < 30, Pregnancy
"""


@patch("agents.protocol_analyzer.bedrock")
def test_analyze_text_returns_protocol_data(mock_bedrock):
    """Agent 1 should parse LLM JSON into a ProtocolData object."""
    mock_bedrock.invoke.return_value = MOCK_LLM_RESPONSE

    analyzer = ProtocolAnalyzer()
    result = analyzer.analyze_text(SAMPLE_TEXT)

    assert isinstance(result, ProtocolData)
    assert result.phase == "PHASE2"
    assert result.sample_size == 120
    assert len(result.inclusion_criteria) == 3
    assert len(result.exclusion_criteria) == 3
    assert result.confidence_score == pytest.approx(0.92)


@patch("agents.protocol_analyzer.bedrock")
def test_analyze_text_handles_json_error(mock_bedrock):
    """Agent 1 should return empty ProtocolData on malformed JSON."""
    mock_bedrock.invoke.return_value = "This is not JSON"

    analyzer = ProtocolAnalyzer()
    result = analyzer.analyze_text(SAMPLE_TEXT)

    assert isinstance(result, ProtocolData)
    assert result.trial_title == ""
    assert result.inclusion_criteria == []


@patch("agents.protocol_analyzer.bedrock")
def test_summary_output(mock_bedrock):
    """ProtocolData.summary() should return a non-empty string."""
    mock_bedrock.invoke.return_value = MOCK_LLM_RESPONSE

    analyzer = ProtocolAnalyzer()
    result = analyzer.analyze_text(SAMPLE_TEXT)

    summary = result.summary()
    assert "PHASE2" in summary
    assert "120" in summary


@patch("agents.protocol_analyzer.bedrock")
def test_bedrock_called_once_for_short_text(mock_bedrock):
    """Short texts should require exactly 1 Bedrock call."""
    mock_bedrock.invoke.return_value = MOCK_LLM_RESPONSE

    analyzer = ProtocolAnalyzer()
    analyzer.analyze_text(SAMPLE_TEXT)

    assert mock_bedrock.invoke.call_count == 1
