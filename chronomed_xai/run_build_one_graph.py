from pathlib import Path
import pandas as pd

from src.graph_builder import build_patient_graph


DATA_PATH = Path("data/processed")

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

selected_patient_id = "P000001"

graph = build_patient_graph(
    selected_patient_id,
    patients,
    admissions,
    events
)

print("Temporal Knowledge Graph created successfully.")
print("Patient ID:", selected_patient_id)
print("Total nodes:", graph.number_of_nodes())
print("Total edges:", graph.number_of_edges())

print("\nFirst 10 nodes:")
for node, attributes in list(graph.nodes(data=True))[:10]:
    print(node, "->", attributes)

print("\nFirst 10 edges:")
for source, target, attributes in list(graph.edges(data=True))[:10]:
    print(source, "->", target, "->", attributes)