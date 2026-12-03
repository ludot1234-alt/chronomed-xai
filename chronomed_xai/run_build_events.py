from pathlib import Path
import pandas as pd
from src.event_builder import build_clinical_events

DATA_PATH = Path("data/processed")

admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
diagnoses = pd.read_csv(DATA_PATH / "diagnoses_clean.csv")
labs = pd.read_csv(DATA_PATH / "lab_events_clean.csv")
medications = pd.read_csv(DATA_PATH / "medications_clean.csv")

events = build_clinical_events(admissions, diagnoses, labs, medications)

events.to_csv(DATA_PATH / "clinical_events.csv", index=False)

print("Total clinical events:", len(events))
print(events.head(20))