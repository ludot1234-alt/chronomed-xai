from pathlib import Path
from src.data_loader import load_synthetic_data
from src.preprocessing import clean_data

OUTPUT_PATH = Path("data/processed")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

patients, admissions, diagnoses, labs, medications = load_synthetic_data()

patients, admissions, diagnoses, labs, medications = clean_data(
    patients, admissions, diagnoses, labs, medications
)

patients.to_csv(OUTPUT_PATH / "patients_clean.csv", index=False)
admissions.to_csv(OUTPUT_PATH / "admissions_clean.csv", index=False)
diagnoses.to_csv(OUTPUT_PATH / "diagnoses_clean.csv", index=False)
labs.to_csv(OUTPUT_PATH / "lab_events_clean.csv", index=False)
medications.to_csv(OUTPUT_PATH / "medications_clean.csv", index=False)

print("Preprocessing complete.")
print("Lab status counts:")
print(labs["status"].value_counts())