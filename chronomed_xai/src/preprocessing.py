import pandas as pd


def get_lab_status(lab_name, value):
    reference_ranges = {
        "WBC": (4.0, 11.0),
        "Hemoglobin": (12.0, 17.0),
        "Creatinine": (0.6, 1.3),
        "Glucose": (70.0, 140.0),
        "Sodium": (135.0, 145.0),
        "Potassium": (3.5, 5.0)
    }

    if lab_name not in reference_ranges:
        return "unknown"

    low, high = reference_ranges[lab_name]

    if value < low:
        return "low"
    if value > high:
        return "high"

    return "normal"


def clean_data(patients, admissions, diagnoses, labs, medications):
    patients = patients.copy()
    admissions = admissions.copy()
    diagnoses = diagnoses.copy()
    labs = labs.copy()
    medications = medications.copy()

    admissions["admit_time"] = pd.to_datetime(admissions["admit_time"])
    admissions["discharge_time"] = pd.to_datetime(admissions["discharge_time"])

    labs["lab_time"] = pd.to_datetime(labs["lab_time"])

    medications["start_time"] = pd.to_datetime(medications["start_time"])
    medications["end_time"] = pd.to_datetime(medications["end_time"])

    patients = patients.drop_duplicates()
    admissions = admissions.drop_duplicates()
    diagnoses = diagnoses.drop_duplicates()
    labs = labs.drop_duplicates()
    medications = medications.drop_duplicates()

    diagnoses = diagnoses.dropna(
        subset=["patient_id", "admission_id", "diagnosis_description"]
    )

    labs = labs.dropna(
        subset=["patient_id", "admission_id", "lab_time", "lab_name", "value"]
    )

    medications = medications.dropna(
        subset=["patient_id", "admission_id", "drug_name", "start_time"]
    )

    labs["status"] = labs.apply(
        lambda row: get_lab_status(row["lab_name"], row["value"]),
        axis=1
    )

    return patients, admissions, diagnoses, labs, medications