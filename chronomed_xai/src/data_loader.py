from pathlib import Path
import pandas as pd


RAW_DATA_PATH = Path("data/raw")


def load_synthetic_data():
    patients = pd.read_csv(RAW_DATA_PATH / "patients.csv")
    admissions = pd.read_csv(RAW_DATA_PATH / "admissions.csv")
    diagnoses = pd.read_csv(RAW_DATA_PATH / "diagnoses.csv")
    labs = pd.read_csv(RAW_DATA_PATH / "lab_events.csv")
    medications = pd.read_csv(RAW_DATA_PATH / "medications.csv")

    return patients, admissions, diagnoses, labs, medications   