from pathlib import Path
import pandas as pd

from src.graph_builder import build_patient_graph
from src.graph_visualizer import visualize_graph


DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("outputs/graphs")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

events["event_time"] = pd.to_datetime(events["event_time"])

selected_patient_id = "P000001"

# ---------------------------------------------------
# 1. Create and save chronological timeline table
# ---------------------------------------------------
patient_events = events[
    events["patient_id"] == selected_patient_id
].sort_values("event_time")

timeline_columns = [
    "event_time",
    "admission_id",
    "event_type",
    "event_name",
    "value",
    "unit",
    "status",
    "details"
]

timeline_table = patient_events[timeline_columns]

timeline_file = OUTPUT_PATH / f"{selected_patient_id}_timeline.csv"
timeline_table.to_csv(timeline_file, index=False)

print("Timeline table created successfully.")
print("Timeline file:", timeline_file)
print("\nFirst 20 timeline events:")
print(timeline_table.head(20).to_string(index=False))

# ---------------------------------------------------
# 2. Build Temporal Knowledge Graph
# ---------------------------------------------------
graph = build_patient_graph(
    selected_patient_id,
    patients,
    admissions,
    events
)

print("\nTemporal Knowledge Graph created successfully.")
print("Total nodes:", graph.number_of_nodes())
print("Total edges:", graph.number_of_edges())

# ---------------------------------------------------
# 3. Create interactive HTML graph visualization
# ---------------------------------------------------
html_file = OUTPUT_PATH / f"{selected_patient_id}_graph.html"

visualize_graph(
    graph,
    output_file=str(html_file)
)

print("\nInteractive graph visualization created successfully.")
print("HTML graph file:", html_file)
print("\nOpen this file in your browser to see the graph.")