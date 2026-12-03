import pandas as pd


def build_clinical_events(admissions, diagnoses, labs, medications):
    event_frames = []

    admission_events = admissions[
        ["patient_id", "admission_id", "admit_time", "admission_type"]
    ].copy()

    admission_events["event_time"] = admission_events["admit_time"]
    admission_events["event_type"] = "admission"
    admission_events["event_name"] = (
        admission_events["admission_type"] + " admission"
    )
    admission_events["value"] = None
    admission_events["unit"] = None
    admission_events["status"] = "started"
    admission_events["details"] = None

    admission_events = admission_events[
        [
            "patient_id", "admission_id", "event_time", "event_type",
            "event_name", "value", "unit", "status", "details"
        ]
    ]

    diagnosis_events = diagnoses.merge(
        admissions[["admission_id", "admit_time"]],
        on="admission_id",
        how="left"
    )

    diagnosis_events["event_time"] = diagnosis_events["admit_time"]
    diagnosis_events["event_type"] = "diagnosis"
    diagnosis_events["event_name"] = diagnosis_events["diagnosis_description"]
    diagnosis_events["value"] = None
    diagnosis_events["unit"] = None
    diagnosis_events["status"] = "recorded"
    diagnosis_events["details"] = "ICD: " + diagnosis_events["icd_code"].astype(str)

    diagnosis_events = diagnosis_events[
        [
            "patient_id", "admission_id", "event_time", "event_type",
            "event_name", "value", "unit", "status", "details"
        ]
    ]

    lab_events = labs.copy()

    lab_events["event_time"] = lab_events["lab_time"]
    lab_events["event_type"] = "lab"
    lab_events["event_name"] = lab_events["lab_name"]
    lab_events["details"] = "Laboratory observation"

    lab_events = lab_events[
        [
            "patient_id", "admission_id", "event_time", "event_type",
            "event_name", "value", "unit", "status", "details"
        ]
    ]

    treatment_events = medications.copy()

    treatment_events["event_time"] = treatment_events["start_time"]
    treatment_events["event_type"] = "treatment"
    treatment_events["event_name"] = treatment_events["drug_name"]
    treatment_events["value"] = None
    treatment_events["unit"] = None
    treatment_events["status"] = "started"

    treatment_events["details"] = (
        "Dose: " + treatment_events["dose"].astype(str)
        + "; Route: " + treatment_events["route"].astype(str)
    )

    treatment_events = treatment_events[
        [
            "patient_id", "admission_id", "event_time", "event_type",
            "event_name", "value", "unit", "status", "details"
        ]
    ]

    outcome_events = admissions[
        ["patient_id", "admission_id", "discharge_time", "discharge_status"]
    ].copy()

    outcome_events["event_time"] = outcome_events["discharge_time"]
    outcome_events["event_type"] = "outcome"
    outcome_events["event_name"] = "Discharge"
    outcome_events["value"] = None
    outcome_events["unit"] = None
    outcome_events["status"] = outcome_events["discharge_status"]
    outcome_events["details"] = "Discharge outcome"

    outcome_events = outcome_events[
        [
            "patient_id", "admission_id", "event_time", "event_type",
            "event_name", "value", "unit", "status", "details"
        ]
    ]

    events = pd.concat(
        [
            admission_events,
            diagnosis_events,
            lab_events,
            treatment_events,
            outcome_events
        ],
        ignore_index=True
    )

    events["event_id"] = [
        f"E{index:09d}" for index in range(1, len(events) + 1)
    ]

    events["event_time"] = pd.to_datetime(events["event_time"])

    events = events.sort_values(
        ["patient_id", "event_time", "event_type"]
    ).reset_index(drop=True)

    return events