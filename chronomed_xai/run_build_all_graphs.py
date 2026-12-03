from pathlib import Path
import pickle
import pandas as pd
from src.graph_builder import build_patient_graph

DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("outputs/graphs")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

all_graphs = {}

for patient_id in patients["patient_id"].unique():
    all_graphs[patient_id] = build_patient_graph(
        patient_id,
        patients,
        admissions,
        events
    )

with open(OUTPUT_PATH / "all_patient_graphs.pkl", "wb") as file:
    pickle.dump(all_graphs, file)

print("Graphs created:", len(all_graphs))