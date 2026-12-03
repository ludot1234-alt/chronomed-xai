import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


def build_patient_features(patients, admissions, events):
    base = patients[["patient_id", "age", "sex"]].copy()

    base["sex_encoded"] = base["sex"].map({"M": 0, "F": 1})

    admissions = admissions.copy()
    admissions["admit_time"] = pd.to_datetime(admissions["admit_time"])
    admissions["discharge_time"] = pd.to_datetime(admissions["discharge_time"])

    admissions["length_of_stay_days"] = (
        admissions["discharge_time"] - admissions["admit_time"]
    ).dt.total_seconds() / 86400

    admission_features = admissions.groupby("patient_id").agg(
        total_admissions=("admission_id", "nunique"),
        average_los_days=("length_of_stay_days", "mean")
    ).reset_index()

    diagnosis_events = events[
        events["event_type"] == "diagnosis"
    ].groupby("patient_id")["event_name"].apply(list)

    diagnosis_lists = diagnosis_events.reindex(
        base["patient_id"], fill_value=[]
    ).tolist()

    diagnosis_encoder = MultiLabelBinarizer()
    diagnosis_matrix = diagnosis_encoder.fit_transform(diagnosis_lists)

    diagnosis_features = pd.DataFrame(
        diagnosis_matrix,
        columns=[
            f"diagnosis_{name}"
            for name in diagnosis_encoder.classes_
        ]
    )

    diagnosis_features["patient_id"] = base["patient_id"].values

    treatment_events = events[
        events["event_type"] == "treatment"
    ].groupby("patient_id")["event_name"].apply(list)

    treatment_lists = treatment_events.reindex(
        base["patient_id"], fill_value=[]
    ).tolist()

    treatment_encoder = MultiLabelBinarizer()
    treatment_matrix = treatment_encoder.fit_transform(treatment_lists)

    treatment_features = pd.DataFrame(
        treatment_matrix,
        columns=[
            f"treatment_{name}"
            for name in treatment_encoder.classes_
        ]
    )

    treatment_features["patient_id"] = base["patient_id"].values

    abnormal_lab_counts = events[
        (events["event_type"] == "lab")
        & (events["status"].isin(["high", "low"]))
    ].groupby("patient_id").size().reset_index(
        name="abnormal_lab_count"
    )

    features = base.merge(
        admission_features,
        on="patient_id",
        how="left"
    )

    features = features.merge(
        abnormal_lab_counts,
        on="patient_id",
        how="left"
    )

    features = features.merge(
        diagnosis_features,
        on="patient_id",
        how="left"
    )

    features = features.merge(
        treatment_features,
        on="patient_id",
        how="left"
    )

    features = features.fillna(0)

    return features


def calculate_similarity_matrix(features):
    numeric_columns = [
        column for column in features.columns
        if column not in ["patient_id", "sex"]
    ]

    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(
        features[numeric_columns]
    )

    similarity_matrix = cosine_similarity(feature_matrix)

    return similarity_matrix


def get_top_similar_patients(
    patient_id,
    features,
    similarity_matrix,
    top_k=5
):
    patient_index = features.index[
        features["patient_id"] == patient_id
    ][0]

    similarity_scores = similarity_matrix[patient_index]
    sorted_indices = similarity_scores.argsort()[::-1]

    similar_patients = []

    for index in sorted_indices:
        candidate_id = features.iloc[index]["patient_id"]

        if candidate_id == patient_id:
            continue

        similar_patients.append(
            {
                "patient_id": candidate_id,
                "similarity_score": round(
                    float(similarity_scores[index]), 3
                )
            }
        )

        if len(similar_patients) == top_k:
            break

    return pd.DataFrame(similar_patients)