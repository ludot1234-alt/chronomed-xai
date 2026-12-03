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


DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("outputs/similarity")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

print("Loading processed data...")

patients = pd.read_csv(DATA_PATH / "patients_clean.csv")
admissions = pd.read_csv(DATA_PATH / "admissions_clean.csv")
events = pd.read_csv(DATA_PATH / "clinical_events.csv")

events["event_time"] = pd.to_datetime(events["event_time"])

selected_patient_id = "P000001"

if selected_patient_id not in patients["patient_id"].values:
    print(f"Patient {selected_patient_id} was not found.")
    raise SystemExit

print("Selected patient:", selected_patient_id)

# -------------------------------------------------
# 1. Build current patient's chronological sequence
# -------------------------------------------------
selected_sequence = get_patient_event_sequence(
    selected_patient_id,
    events
)

print("\nSelected patient event sequence:")
print(selected_sequence[:15])

print("\nTotal events in selected patient sequence:", len(selected_sequence))

# -------------------------------------------------
# 2. Calculate existing feature-based similarity
# -------------------------------------------------
print("\nBuilding feature vectors...")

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

print("\nTop 20 feature-similar patients found.")

# -------------------------------------------------
# 3. Calculate temporal Jaccard similarity
# -------------------------------------------------
temporal_results = []

for _, row in feature_results.iterrows():
    candidate_patient_id = row["patient_id"]
    feature_score = row["similarity_score"]

    candidate_sequence = get_patient_event_sequence(
        candidate_patient_id,
        events
    )

    temporal_score = jaccard_event_similarity(
        selected_sequence,
        candidate_sequence
    )

    hybrid_score = calculate_hybrid_score(
        feature_score,
        temporal_score
    )

    temporal_results.append(
        {
            "patient_id": candidate_patient_id,
            "feature_score": round(float(feature_score), 3),
            "event_sequence_score": round(float(temporal_score), 3),
            "hybrid_score": round(float(hybrid_score), 3),
            "candidate_event_count": len(candidate_sequence)
        }
    )

# -------------------------------------------------
# 4. Rank by hybrid similarity and choose top 5
# -------------------------------------------------
results = pd.DataFrame(temporal_results)

results = results.sort_values(
    "hybrid_score",
    ascending=False
).head(5)

print("\nTop 5 temporally similar historical patients:")
print(results.to_string(index=False))

output_file = OUTPUT_PATH / f"{selected_patient_id}_temporal_similarity.csv"

results.to_csv(output_file, index=False)

print("\nResults saved to:")
print(output_file)