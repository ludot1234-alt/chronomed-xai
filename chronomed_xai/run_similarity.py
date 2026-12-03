from pathlib import Path
import pandas as pd

from src.similarity import (
    build_patient_features,
    calculate_similarity_matrix,
    get_top_similar_patients
)

DATA_PATH = Path("data/processed")

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

features = build_patient_features(patients, admissions, events)
similarity_matrix = calculate_similarity_matrix(features)

selected_patient_id = "P000004"

results = get_top_similar_patients(
    selected_patient_id,
    features,
    similarity_matrix,
    top_k=5
)

print(results)