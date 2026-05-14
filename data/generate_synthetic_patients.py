"""
data/generate_synthetic_patients.py
Generate realistic synthetic patient profiles for testing.
No real patient data — fully synthetic using Faker.
"""

import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

CONDITIONS = [
    "Type 2 Diabetes Mellitus",
    "Type 1 Diabetes Mellitus",
    "Hypertension + Type 2 Diabetes",
    "Obesity + Type 2 Diabetes",
    "LADA (Latent Autoimmune Diabetes)",
]

MEDICATIONS = [
    "Metformin 1000mg",
    "Metformin 500mg",
    "Metformin 1000mg, Sitagliptin",
    "Metformin 500mg, Insulin Glargine",
    "Metformin 1000mg, Empagliflozin",
    "Insulin Glargine only",
    "No current medication",
]

COMORBIDITIES = [
    "None",
    "Hypertension",
    "Dyslipidemia",
    "Obesity",
    "Chronic Kidney Disease",
    "Heart Failure",
    "Recent MI (3 months ago)",
    "Non-alcoholic fatty liver disease",
]


def generate_patients(n: int = 100) -> pd.DataFrame:
    """
    Generate n synthetic patient profiles.

    Args:
        n: Number of patients to generate

    Returns:
        DataFrame with patient profiles
    """
    patients = []
    for i in range(n):
        age = random.randint(25, 90)
        egfr = max(10, random.gauss(75, 25))
        hba1c = round(random.uniform(6.5, 12.0), 1)
        bmi = round(random.gauss(30, 6), 1)

        patients.append({
            "patient_id": f"P{str(i+1).zfill(3)}",
            "age": age,
            "gender": random.choice(["Male", "Female"]),
            "condition": random.choice(CONDITIONS),
            "hba1c": hba1c,
            "bmi": max(18.0, min(bmi, 55.0)),
            "egfr": round(max(10, min(egfr, 120)), 0),
            "diabetes_duration_months": random.randint(1, 240),
            "current_medications": random.choice(MEDICATIONS),
            "comorbidities": random.choice(COMORBIDITIES),
            "pregnant": random.choice([True, False]) if i % 5 == 0 else False,
            "recent_cv_event": random.choice([True, False]) if i % 7 == 0 else False,
        })

    df = pd.DataFrame(patients)
    return df


if __name__ == "__main__":
    df = generate_patients(100)
    df.to_csv("synthetic_patients.csv", index=False)
    print(f"Generated {len(df)} synthetic patients")
    print(df.head())
