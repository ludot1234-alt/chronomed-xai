from pathlib import Path
import pandas as pd

from src.explainability import create_case_explanation


DATA_PATH = Path("data/processed")
SIMILARITY_PATH = Path("outputs/similarity")
REPORT_PATH = Path("outputs/reports")

REPORT_PATH.mkdir(parents=True, exist_ok=True)

selected_patient_id = "P000001"

events = pd.read_csv(
    DATA_PATH / "clinical_events.csv"
)

similarity_file = (
    SIMILARITY_PATH /
    f"{selected_patient_id}_temporal_similarity.csv"
)

if not similarity_file.exists():
    print("Temporal similarity result file was not found.")
    print("Run 'python run_temporal_similarity.py' first.")
    raise SystemExit

similar_cases = pd.read_csv(similarity_file)

print("Creating Explainable AI output for:", selected_patient_id)

all_explanations = []

for _, row in similar_cases.iterrows():
    explanation = create_case_explanation(
        current_patient_id=selected_patient_id,
        historical_patient_id=row["patient_id"],
        feature_score=row["feature_score"],
        event_sequence_score=row["event_sequence_score"],
        hybrid_score=row["hybrid_score"],
        events=events
    )

    print("\n" + "=" * 80)
    print(explanation)

    all_explanations.append(explanation)

output_file = (
    REPORT_PATH /
    f"{selected_patient_id}_xai_explanations.txt"
)

with open(output_file, "w", encoding="utf-8") as file:
    file.write(
        f"Explainable Similar-Case Retrieval for {selected_patient_id}\n"
    )
    file.write("=" * 80 + "\n\n")
    file.write("\n\n" + "=" * 80 + "\n\n".join(all_explanations))

print("\nXAI explanations created successfully.")
print("Saved file:", output_file)