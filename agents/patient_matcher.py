"""
agents/patient_matcher.py
Agent 3 — Matches patient profiles against trial eligibility criteria.

Input : ProtocolData + list of patient profiles
Output: Scored list of eligible/ineligible patients with explanations
"""

import json
import logging
import pandas as pd
from dataclasses import dataclass, field, asdict
from agents.protocol_analyzer import ProtocolData
from utils.bedrock_client import bedrock

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a clinical trial eligibility specialist. 
Your role is to evaluate patient profiles against trial inclusion and exclusion criteria.
Be rigorous: a patient must meet ALL inclusion criteria and NONE of the exclusion criteria.
Always explain your reasoning clearly. Respond with valid JSON only."""

MATCHING_PROMPT = """Evaluate the eligibility of these patients for the following clinical trial.

TRIAL ELIGIBILITY CRITERIA:
Inclusion criteria:
{inclusion_criteria}

Exclusion criteria:
{exclusion_criteria}

Target population:
- Age range: {min_age} to {max_age}
- Gender: {gender}

PATIENT PROFILES:
{patients_json}

For each patient, return a JSON array with objects having this structure:
{{
  "patient_id": "string",
  "eligible": "boolean",
  "score": "float 0-1 (1 = perfectly eligible, 0 = clearly ineligible)",
  "met_inclusion": ["list of inclusion criteria the patient meets"],
  "failed_inclusion": ["list of inclusion criteria the patient does NOT meet"],
  "triggered_exclusion": ["list of exclusion criteria that disqualify the patient"],
  "explanation": "string — 2-3 sentence plain language explanation",
  "recommended_action": "ENROLL | SCREEN_FURTHER | EXCLUDE"
}}

Return only the JSON array, no other text."""


@dataclass
class PatientMatch:
    """Result for a single patient."""
    patient_id: str
    eligible: bool
    score: float
    met_inclusion: list = field(default_factory=list)
    failed_inclusion: list = field(default_factory=list)
    triggered_exclusion: list = field(default_factory=list)
    explanation: str = ""
    recommended_action: str = "SCREEN_FURTHER"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MatchingResults:
    """Aggregated results for all patients."""
    total_patients: int = 0
    eligible_count: int = 0
    excluded_count: int = 0
    screen_further_count: int = 0
    matches: list[PatientMatch] = field(default_factory=list)

    def eligible_patients(self) -> list[PatientMatch]:
        return [m for m in self.matches if m.eligible]

    def ineligible_patients(self) -> list[PatientMatch]:
        return [m for m in self.matches if not m.eligible]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([m.to_dict() for m in self.matches])

    def summary(self) -> str:
        rate = self.eligible_count / self.total_patients * 100 if self.total_patients else 0
        return (
            f"Patients evaluated: {self.total_patients}\n"
            f"Eligible: {self.eligible_count} ({rate:.1f}%)\n"
            f"Excluded: {self.excluded_count}\n"
            f"Screen further: {self.screen_further_count}"
        )


class PatientMatcher:
    """
    Agent 3: Evaluates patient profiles against trial eligibility criteria.

    Processes patients in batches to stay within context window limits.

    Usage:
        matcher = PatientMatcher()
        patients = pd.read_csv("data/synthetic_patients.csv")
        results = matcher.match(protocol_data, patients)
        print(results.summary())
    """

    BATCH_SIZE = 10  # Patients per API call

    def match(
        self,
        protocol: ProtocolData,
        patients: pd.DataFrame | list[dict],
    ) -> MatchingResults:
        """
        Match patients against protocol eligibility criteria.

        Args:
            protocol: Extracted protocol data from Agent 1
            patients: DataFrame or list of patient profile dicts

        Returns:
            MatchingResults with scores and explanations
        """
        if isinstance(patients, pd.DataFrame):
            patient_list = patients.to_dict(orient="records")
        else:
            patient_list = patients

        logger.info(f"Matching {len(patient_list)} patients against '{protocol.trial_title}'")

        # Process in batches
        all_matches = []
        batches = [
            patient_list[i: i + self.BATCH_SIZE]
            for i in range(0, len(patient_list), self.BATCH_SIZE)
        ]

        for i, batch in enumerate(batches):
            logger.info(f"Processing batch {i+1}/{len(batches)}")
            batch_matches = self._match_batch(protocol, batch)
            all_matches.extend(batch_matches)

        # Aggregate results
        results = MatchingResults(
            total_patients=len(all_matches),
            eligible_count=sum(1 for m in all_matches if m.eligible),
            excluded_count=sum(1 for m in all_matches
                               if not m.eligible and m.recommended_action == "EXCLUDE"),
            screen_further_count=sum(1 for m in all_matches
                                     if m.recommended_action == "SCREEN_FURTHER"),
            matches=all_matches,
        )
        logger.info(results.summary())
        return results

    def _match_batch(
        self,
        protocol: ProtocolData,
        patients: list[dict],
    ) -> list[PatientMatch]:
        """Run matching on a single batch of patients."""
        prompt = MATCHING_PROMPT.format(
            inclusion_criteria="\n".join(
                f"- {c}" for c in protocol.inclusion_criteria
            ) or "Not specified",
            exclusion_criteria="\n".join(
                f"- {c}" for c in protocol.exclusion_criteria
            ) or "Not specified",
            min_age=protocol.target_population.get("min_age", "Not specified"),
            max_age=protocol.target_population.get("max_age", "Not specified"),
            gender=protocol.target_population.get("gender", "ALL"),
            patients_json=json.dumps(patients, indent=2),
        )

        response = bedrock.invoke(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=3000,
            temperature=0.0,
        )

        return self._parse_matches(response)

    def _parse_matches(self, response: str) -> list[PatientMatch]:
        """Parse JSON array of patient matches."""
        try:
            clean = response.strip().lstrip("```json").rstrip("```").strip()
            data = json.loads(clean)
            return [
                PatientMatch(
                    patient_id=str(p.get("patient_id", "")),
                    eligible=bool(p.get("eligible", False)),
                    score=float(p.get("score", 0.0)),
                    met_inclusion=p.get("met_inclusion", []),
                    failed_inclusion=p.get("failed_inclusion", []),
                    triggered_exclusion=p.get("triggered_exclusion", []),
                    explanation=p.get("explanation", ""),
                    recommended_action=p.get("recommended_action", "SCREEN_FURTHER"),
                )
                for p in data
            ]
        except (json.JSONDecodeError, TypeError) as e:
            logger.error(f"Failed to parse matching response: {e}")
            return []
