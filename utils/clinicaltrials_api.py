"""
utils/clinicaltrials_api.py
Fetch real public trial data from ClinicalTrials.gov API v2.
"""

import logging
import requests
from typing import Optional
import os

logger = logging.getLogger(__name__)
BASE_URL = os.getenv("CLINICALTRIALS_API_BASE", "https://clinicaltrials.gov/api/v2")


def search_trials(
    query: str,
    phase: Optional[str] = None,
    status: str = "RECRUITING",
    max_results: int = 10,
) -> list[dict]:
    """
    Search clinical trials by keyword and filters.

    Args:
        query: Search terms (disease, drug, condition)
        phase: PHASE1, PHASE2, PHASE3, PHASE4
        status: RECRUITING, COMPLETED, NOT_YET_RECRUITING
        max_results: Max number of results

    Returns:
        List of trial summaries
    """
    params = {
        "query.term": query,
        "filter.overallStatus": status,
        "pageSize": max_results,
        "format": "json",
    }
    if phase:
        params["filter.phase"] = phase

    try:
        resp = requests.get(f"{BASE_URL}/studies", params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        studies = data.get("studies", [])
        logger.info(f"Found {len(studies)} trials for query: '{query}'")
        return [_parse_study(s) for s in studies]
    except requests.RequestException as e:
        logger.error(f"ClinicalTrials.gov API error: {e}")
        return []


def get_trial_details(nct_id: str) -> dict:
    """
    Fetch full details for a specific trial by NCT ID.

    Args:
        nct_id: ClinicalTrials.gov identifier (e.g. NCT04280705)

    Returns:
        Trial details dict
    """
    try:
        resp = requests.get(
            f"{BASE_URL}/studies/{nct_id}",
            params={"format": "json"},
            timeout=10,
        )
        resp.raise_for_status()
        return _parse_study(resp.json())
    except requests.RequestException as e:
        logger.error(f"Failed to fetch trial {nct_id}: {e}")
        return {}


def _parse_study(study: dict) -> dict:
    """Extract relevant fields from raw API response."""
    proto = study.get("protocolSection", {})
    id_mod = proto.get("identificationModule", {})
    status_mod = proto.get("statusModule", {})
    design_mod = proto.get("designModule", {})
    eligibility_mod = proto.get("eligibilityModule", {})
    desc_mod = proto.get("descriptionModule", {})

    return {
        "nct_id": id_mod.get("nctId", ""),
        "title": id_mod.get("briefTitle", ""),
        "status": status_mod.get("overallStatus", ""),
        "phase": design_mod.get("phases", []),
        "min_age": eligibility_mod.get("minimumAge", ""),
        "max_age": eligibility_mod.get("maximumAge", ""),
        "gender": eligibility_mod.get("sex", "ALL"),
        "inclusion_criteria": eligibility_mod.get("eligibilityCriteria", ""),
        "brief_summary": desc_mod.get("briefSummary", ""),
        "url": f"https://clinicaltrials.gov/study/{id_mod.get('nctId', '')}",
    }
