"""
tests/test_patient_matcher.py
Unit tests for Agent 3 — Patient Matcher.
"""

import json
import pytest
import pandas as pd
from unittest.mock import patch
from agents.patient_matcher import PatientMatcher, MatchingResults
from agents.protocol_analyzer import ProtocolData


SAMPLE_PROTOCOL = ProtocolData(
    trial_title="Phase II Study of Drug X",
    phase="PHASE2",
    inclusion_criteria=[
        "Adults aged 18-75 years",
        "Type 2 Diabetes for ≥ 6 months",
        "HbA1c between 7.5% and 10.5%",
    ],
    exclusion_criteria=[
        "Type 1 diabetes",
        "Severe renal impairment (eGFR < 30)",
        "Pregnancy",
    ],
    target_population={"min_age": "18 years", "max_age": "75 years", "gender": "ALL"},
)

SAMPLE_PATIENTS = pd.DataFrame([
    {"patient_id": "P001", "age": 58, "gender": "Female",
     "hba1c": 8.2, "egfr": 75, "condition": "Type 2 Diabetes"},
    {"patient_id": "P002", "age": 45, "gender": "Male",
     "hba1c": 9.8, "egfr": 85, "condition": "Type 2 Diabetes"},
])

MOCK_LLM_RESPONSE = json.dumps([
    {
        "patient_id": "P001",
        "eligible": True,
        "score": 0.95,
        "met_inclusion": ["Age criteria", "HbA1c in range", "Type 2 DM"],
        "failed_inclusion": [],
        "triggered_exclusion": [],
        "explanation": "Patient meets all inclusion criteria with no exclusions triggered.",
        "recommended_action": "ENROLL",
    },
    {
        "patient_id": "P002",
        "eligible": True,
        "score": 0.88,
        "met_inclusion": ["Age criteria", "HbA1c in range", "Type 2 DM"],
        "failed_inclusion": [],
        "triggered_exclusion": [],
        "explanation": "Patient eligible. Note current insulin use warrants review.",
        "recommended_action": "SCREEN_FURTHER",
    },
])


@patch("agents.patient_matcher.bedrock")
def test_match_returns_results(mock_bedrock):
    """Patient matcher should return MatchingResults for all patients."""
    mock_bedrock.invoke.return_value = MOCK_LLM_RESPONSE

    matcher = PatientMatcher()
    results = matcher.match(SAMPLE_PROTOCOL, SAMPLE_PATIENTS)

    assert isinstance(results, MatchingResults)
    assert results.total_patients == 2
    assert results.eligible_count == 2


@patch("agents.patient_matcher.bedrock")
def test_to_dataframe(mock_bedrock):
    """Results should convert to a DataFrame with correct shape."""
    mock_bedrock.invoke.return_value = MOCK_LLM_RESPONSE

    matcher = PatientMatcher()
    results = matcher.match(SAMPLE_PROTOCOL, SAMPLE_PATIENTS)
    df = results.to_dataframe()

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "patient_id" in df.columns
    assert "score" in df.columns


@patch("agents.patient_matcher.bedrock")
def test_eligible_filter(mock_bedrock):
    """eligible_patients() should return only eligible patients."""
    mock_bedrock.invoke.return_value = MOCK_LLM_RESPONSE

    matcher = PatientMatcher()
    results = matcher.match(SAMPLE_PROTOCOL, SAMPLE_PATIENTS)

    eligible = results.eligible_patients()
    assert all(p.eligible for p in eligible)
