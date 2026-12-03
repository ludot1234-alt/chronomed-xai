def get_shared_events(
    current_patient_id,
    historical_patient_id,
    events
):
    current_events = events[
        events["patient_id"] == current_patient_id
    ]

    historical_events = events[
        events["patient_id"] == historical_patient_id
    ]

    event_types = [
        "diagnosis",
        "lab",
        "treatment",
        "outcome"
    ]

    shared_results = {}

    for event_type in event_types:
        current_set = set(
            current_events[
                current_events["event_type"] == event_type
            ]["event_name"].astype(str)
        )

        historical_set = set(
            historical_events[
                historical_events["event_type"] == event_type
            ]["event_name"].astype(str)
        )

        shared_results[event_type] = sorted(
            current_set.intersection(historical_set)
        )

    return shared_results


def create_case_explanation(
    current_patient_id,
    historical_patient_id,
    feature_score,
    event_sequence_score,
    hybrid_score,
    events
):
    shared_events = get_shared_events(
        current_patient_id,
        historical_patient_id,
        events
    )

    shared_diagnoses = (
        ", ".join(shared_events["diagnosis"])
        if shared_events["diagnosis"]
        else "No identical diagnosis label found"
    )

    shared_labs = (
        ", ".join(shared_events["lab"])
        if shared_events["lab"]
        else "No identical laboratory event label found"
    )

    shared_treatments = (
        ", ".join(shared_events["treatment"])
        if shared_events["treatment"]
        else "No identical treatment label found"
    )

    shared_outcomes = (
        ", ".join(shared_events["outcome"])
        if shared_events["outcome"]
        else "No identical outcome label found"
    )

    explanation = f"""
Similar historical case: {historical_patient_id}

Feature similarity score: {feature_score}
Event-sequence similarity score: {event_sequence_score}
Hybrid similarity score: {hybrid_score}

Matched diagnoses:
{shared_diagnoses}

Matched laboratory events:
{shared_labs}

Matched treatments:
{shared_treatments}

Matched outcomes:
{shared_outcomes}

Interpretation:
This historical case was retrieved because it has similar structured features
and overlapping clinical-event patterns. The similarity score indicates
pattern resemblance in the available dataset only. It does not prove that
both patients have the same condition or will have the same outcome.
"""

    return explanation.strip()