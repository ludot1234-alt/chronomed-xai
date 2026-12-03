import networkx as nx
import pandas as pd


def build_patient_graph(patient_id, patients, admissions, events):
    graph = nx.DiGraph()

    patient = patients.loc[
        patients["patient_id"] == patient_id
    ].iloc[0]

    patient_node = f"patient:{patient_id}"

    graph.add_node(
        patient_node,
        node_type="Patient",
        patient_id=patient_id,
        age=int(patient["age"]),
        sex=patient["sex"]
    )

    patient_admissions = admissions[
        admissions["patient_id"] == patient_id
    ]

    for _, admission in patient_admissions.iterrows():
        admission_node = f"admission:{admission['admission_id']}"

        graph.add_node(
            admission_node,
            node_type="Admission",
            admission_id=admission["admission_id"],
            admission_type=admission["admission_type"],
            admit_time=str(admission["admit_time"]),
            discharge_time=str(admission["discharge_time"])
        )

        graph.add_edge(
            patient_node,
            admission_node,
            relation="HAS_ADMISSION"
        )

    patient_events = events[
        events["patient_id"] == patient_id
    ].copy()

    patient_events["event_time"] = pd.to_datetime(
        patient_events["event_time"]
    )

    patient_events = patient_events.sort_values("event_time")

    ordered_events = []

    for _, event in patient_events.iterrows():
        event_node = f"event:{event['event_id']}"
        admission_node = f"admission:{event['admission_id']}"

        graph.add_node(
            event_node,
            node_type=event["event_type"],
            event_name=event["event_name"],
            timestamp=str(event["event_time"]),
            value=str(event["value"]),
            unit=str(event["unit"]),
            status=event["status"],
            details=str(event["details"])
        )

        graph.add_edge(
            admission_node,
            event_node,
            relation=f"HAS_{event['event_type'].upper()}",
            timestamp=str(event["event_time"])
        )

        ordered_events.append(
            {
                "node": event_node,
                "time": event["event_time"],
                "type": event["event_type"]
            }
        )

    for index in range(len(ordered_events) - 1):
        current_event = ordered_events[index]
        next_event = ordered_events[index + 1]

        gap_hours = (
            next_event["time"] - current_event["time"]
        ).total_seconds() / 3600

        graph.add_edge(
            current_event["node"],
            next_event["node"],
            relation="BEFORE",
            time_gap_hours=round(gap_hours, 2)
        )

    return graph