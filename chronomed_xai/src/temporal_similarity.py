import pandas as pd


def get_patient_event_sequence(patient_id, events):
    patient_events = events[
        events["patient_id"] == patient_id
    ].copy()

    patient_events["event_time"] = pd.to_datetime(
        patient_events["event_time"]
    )

    patient_events = patient_events.sort_values("event_time")

    return [
        f"{row['event_type']}:{row['event_name']}"
        for _, row in patient_events.iterrows()
    ]


def jaccard_event_similarity(sequence_a, sequence_b):
    set_a = set(sequence_a)
    set_b = set(sequence_b)

    if not set_a and not set_b:
        return 0.0

    return len(set_a.intersection(set_b)) / len(set_a.union(set_b))


def calculate_hybrid_score(feature_score, temporal_score):
    return (0.70 * feature_score) + (0.30 * temporal_score)