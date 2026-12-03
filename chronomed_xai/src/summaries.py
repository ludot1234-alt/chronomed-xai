import pandas as pd


def create_patient_summary(patient_id, patients, admissions, events):
    patient = patients[
        patients["patient_id"] == patient_id
    ].iloc[0]

    patient_admissions = admissions[
        admissions["patient_id"] == patient_id
    ].copy()

    patient_admissions["admit_time"] = pd.to_datetime(
        patient_admissions["admit_time"]
    )

    patient_admissions = patient_admissions.sort_values(
        "admit_time",
        ascending=False
    )

    latest_admission = patient_admissions.iloc[0]
    latest_admission_id = latest_admission["admission_id"]

    latest_events = events[
        events["admission_id"] == latest_admission_id
    ].copy()

    latest_events["event_time"] = pd.to_datetime(
        latest_events["event_time"]
    )

    latest_events = latest_events.sort_values("event_time")

    diagnoses = latest_events[
        latest_events["event_type"] == "diagnosis"
    ]["event_name"].unique().tolist()

    abnormal_labs = latest_events[
        (latest_events["event_type"] == "lab")
        & (latest_events["status"].isin(["high", "low"]))
    ]

    treatments = latest_events[
        latest_events["event_type"] == "treatment"
    ]["event_name"].unique().tolist()

    abnormal_lab_text = []

    for _, row in abnormal_labs.head(5).iterrows():
        abnormal_lab_text.append(
            f"{row['event_name']} {row['status']} "
            f"({row['value']} {row['unit']})"
        )

    trajectory = []

    for _, row in latest_events.head(12).iterrows():
        trajectory.append(
            f"{row['event_type']}: {row['event_name']}"
        )

    summary = f"""
Patient ID: {patient_id}
Age: {patient['age']}
Sex: {patient['sex']}
Total admissions: {len(patient_admissions)}

Latest admission:
- Admission type: {latest_admission['admission_type']}
- Diagnoses: {', '.join(diagnoses) if diagnoses else 'Not recorded'}
- Abnormal labs: {', '.join(abnormal_lab_text) if abnormal_lab_text else 'No flagged labs'}
- Treatments: {', '.join(treatments) if treatments else 'Not recorded'}
- Discharge outcome: {latest_admission['discharge_status']}

Clinical trajectory:
{' → '.join(trajectory)}
"""

    return summary.strip()

def create_similar_cases_text(
    similar_patients,
    patients,
    admissions,
    events
):
    case_texts = []

    for _, row in similar_patients.iterrows():
        patient_id = row["patient_id"]

        summary = create_patient_summary(
            patient_id,
            patients,
            admissions,
            events
        )

        feature_score = row.get(
            "feature_score",
            row.get("similarity_score", "N/A")
        )

        event_sequence_score = row.get(
            "event_sequence_score",
            "N/A"
        )

        hybrid_score = row.get(
            "hybrid_score",
            "N/A"
        )

        case_text = f"""
Historical Patient ID: {patient_id}
Feature Similarity Score: {feature_score}
Event Sequence Score: {event_sequence_score}
Hybrid Similarity Score: {hybrid_score}

{summary}
"""

        case_texts.append(case_text.strip())

    return ("\n\n" + "=" * 70 + "\n\n").join(case_texts)