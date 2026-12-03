import pandas as pd


def get_graph_evidence(patient_id, events, max_events=12):
    patient_events = events[
        events["patient_id"] == patient_id
    ].copy()

    patient_events["event_time"] = pd.to_datetime(
        patient_events["event_time"]
    )

    patient_events = patient_events.sort_values(
        "event_time"
    ).head(max_events)

    evidence = []

    for _, row in patient_events.iterrows():
        evidence.append(
            f"{row['event_time']}: "
            f"{row['event_type']} - {row['event_name']} "
            f"({row['status']})"
        )

    return "\n".join(evidence)