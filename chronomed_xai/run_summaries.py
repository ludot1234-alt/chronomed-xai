from pathlib import Path
import pandas as pd
from src.summaries import create_patient_summary

DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("outputs/summaries")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

all_summaries = {}

for patient_id in patients["patient_id"].unique():
    summary = create_patient_summary(
        patient_id, patients, admissions, events
    )

    all_summaries[patient_id] = summary

    with open(
        OUTPUT_PATH / f"{patient_id}.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(summary)

print(all_summaries["P000004"])