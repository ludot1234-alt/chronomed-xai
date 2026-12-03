from pathlib import Path
import pandas as pd

from src.similarity import (
    build_patient_features,
    calculate_similarity_matrix,
    get_top_similar_patients
)

from src.temporal_similarity import (
    get_patient_event_sequence,
    jaccard_event_similarity,
    calculate_hybrid_score
)

from src.summaries import (
    create_patient_summary,
    create_similar_cases_text
)

from src.evidence_builder import get_graph_evidence
from src.rag_pipeline import build_rag_prompt
from src.template_generator import generate_template_response


DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("outputs/reports")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

events["event_time"] = pd.to_datetime(events["event_time"])

selected_patient_id = "P000004"

print("Selected patient:", selected_patient_id)

# ----------------------------------------------
# 1. Current patient summary and graph evidence
# ----------------------------------------------
current_summary = create_patient_summary(
    selected_patient_id,
    patients,
    admissions,
    events
)

graph_evidence = get_graph_evidence(
    selected_patient_id,
    events,
    max_events=12
)

# ----------------------------------------------
# 2. Feature similarity
# ----------------------------------------------
features = build_patient_features(
    patients,
    admissions,
    events
)

similarity_matrix = calculate_similarity_matrix(features)

feature_results = get_top_similar_patients(
    selected_patient_id,
    features,
    similarity_matrix,
    top_k=20
)

# ----------------------------------------------
# 3. Temporal and hybrid similarity
# ----------------------------------------------
selected_sequence = get_patient_event_sequence(
    selected_patient_id,
    events
)

hybrid_rows = []

for _, row in feature_results.iterrows():
    candidate_id = row["patient_id"]
    feature_score = float(row["similarity_score"])

    candidate_sequence = get_patient_event_sequence(
        candidate_id,
        events
    )

    event_sequence_score = jaccard_event_similarity(
        selected_sequence,
        candidate_sequence
    )

    hybrid_score = calculate_hybrid_score(
        feature_score,
        event_sequence_score
    )

    hybrid_rows.append(
        {
            "patient_id": candidate_id,
            "feature_score": round(feature_score, 3),
            "event_sequence_score": round(event_sequence_score, 3),
            "hybrid_score": round(hybrid_score, 3)
        }
    )

similar_cases = pd.DataFrame(hybrid_rows)

similar_cases = similar_cases.sort_values(
    "hybrid_score",
    ascending=False
).head(3)

print("\nTop 3 similar historical patients:")
print(similar_cases.to_string(index=False))

# ----------------------------------------------
# 4. Convert similar cases into RAG text
# ----------------------------------------------
similar_case_text = create_similar_cases_text(
    similar_cases,
    patients,
    admissions,
    events
)

# ----------------------------------------------
# 5. Build the RAG prompt
# ----------------------------------------------
prompt = build_rag_prompt(
    current_summary,
    graph_evidence,
    similar_case_text
)

# ----------------------------------------------
# 6. Generate template-based response
# ----------------------------------------------
response = generate_template_response(
    selected_patient_id,
    current_summary,
    graph_evidence,
    similar_case_text
)

print("\nRAG context and template response generated successfully.")

report_file = OUTPUT_PATH / f"{selected_patient_id}_rag_template_report.txt"

with open(report_file, "w", encoding="utf-8") as file:
    file.write("RAG PROMPT\n")
    file.write("=" * 80 + "\n")
    file.write(prompt)
    file.write("\n\n")
    file.write("TEMPLATE-BASED RESPONSE\n")
    file.write("=" * 80 + "\n")
    file.write(response)

print("Saved report:", report_file)