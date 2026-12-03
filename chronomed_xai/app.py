# ChronoMed-XAI Clinical Decision Support Dashboard
import os
from pathlib import Path
import pandas as pd
import streamlit as st

# Domain modules
from src.summaries import (
    create_patient_summary,
    create_similar_cases_text
)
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
from src.explainability import (
    get_shared_events,
    create_case_explanation
)
from src.graph_builder import build_patient_graph
from src.graph_visualizer import visualize_graph
from src.evidence_builder import get_graph_evidence
from src.rag_pipeline import build_rag_prompt
from src.template_generator import generate_template_response
from src.local_llm import generate_with_ollama
from src.gemini_llm import generate_with_gemini


st.set_page_config(
    page_title="ChronoMed-XAI",
    page_icon="🏥",
    layout="wide"
)

# -----------------------------------------------------------------------------
# Data Loading & Caching
# -----------------------------------------------------------------------------
DATA_PATH = Path("data/processed")


@st.cache_data
def load_processed_data():
    patients_df = pd.read_csv(DATA_PATH / "patients_clean.csv")
    admissions_df = pd.read_csv(DATA_PATH / "admissions_clean.csv")
    events_df = pd.read_csv(DATA_PATH / "clinical_events.csv")
    events_df["event_time"] = pd.to_datetime(events_df["event_time"])
    return patients_df, admissions_df, events_df


patients, admissions, events = load_processed_data()


@st.cache_data
def get_similarity_data():
    patient_features = build_patient_features(
        patients,
        admissions,
        events
    )
    sim_matrix = calculate_similarity_matrix(
        patient_features
    )
    return patient_features, sim_matrix


@st.cache_data
def get_hybrid_similar_cases(selected_patient_id: str, top_k: int = 5) -> pd.DataFrame:
    features, sim_matrix = get_similarity_data()
    top_candidates = get_top_similar_patients(
        selected_patient_id,
        features,
        sim_matrix,
        top_k=20
    )
    cur_seq = get_patient_event_sequence(selected_patient_id, events)
    cand_ids = top_candidates["patient_id"].tolist()
    subset_events = events[events["patient_id"].isin(cand_ids)].sort_values("event_time")
    cand_seqs = {
        pid: [f"{t}:{n}" for t, n in zip(g["event_type"], g["event_name"])]
        for pid, g in subset_events.groupby("patient_id")
    }

    hybrid_rows = []
    for _, row in top_candidates.iterrows():
        cand_id = row["patient_id"]
        cand_seq = cand_seqs.get(cand_id, [])
        seq_score = jaccard_event_similarity(cur_seq, cand_seq)
        h_score = calculate_hybrid_score(row["similarity_score"], seq_score)
        hybrid_rows.append({
            "patient_id": cand_id,
            "hybrid_score": round(float(h_score), 3),
            "feature_score": round(float(row["similarity_score"]), 3),
            "event_sequence_score": round(float(seq_score), 3),
            "candidate_event_count": len(cand_seq)
        })

    results = pd.DataFrame(hybrid_rows).sort_values("hybrid_score", ascending=False).head(top_k)

    # Save to outputs/similarity/ for consistency with run_temporal_similarity.py
    sim_dir = Path("outputs/similarity")
    sim_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(sim_dir / f"{selected_patient_id}_temporal_similarity.csv", index=False)

    return results


def load_or_generate_graph(selected_patient_id: str, force_regenerate: bool = False) -> str:
    graph_dir = Path("outputs/graphs")
    graph_dir.mkdir(parents=True, exist_ok=True)
    graph_file = graph_dir / f"{selected_patient_id}_graph.html"
    timeline_file = graph_dir / f"{selected_patient_id}_timeline.csv"

    if graph_file.exists() and not force_regenerate:
        with open(graph_file, "r", encoding="utf-8") as file:
            return file.read()

    # Automatically build Temporal Knowledge Graph for the selected patient
    patient_graph = build_patient_graph(
        selected_patient_id,
        patients,
        admissions,
        events
    )
    graph_html = visualize_graph(
        patient_graph,
        output_file=str(graph_file)
    )

    # Save timeline CSV for consistency with batch visualizer
    selected_events = events[
        events["patient_id"] == selected_patient_id
    ].sort_values("event_time")
    timeline_cols = [
        "event_time",
        "admission_id",
        "event_type",
        "event_name",
        "value",
        "unit",
        "status",
        "details"
    ]
    selected_events[timeline_cols].to_csv(timeline_file, index=False)

    return graph_html


# -----------------------------------------------------------------------------
# Header & Patient Selection
# -----------------------------------------------------------------------------
st.title("🏥 ChronoMed-XAI")
st.caption(
    "Explainable Temporal Knowledge Graph, Similar Historical Case Retrieval, "
    "RAG, and Clinical Decision Support"
)

# st.warning(
#     "⚠️ Research prototype using synthetic EHR-style data. "
#     "This system does not provide medical diagnosis, prescription, "
#     "or replace qualified clinical judgment."
# )


patient_id = st.selectbox(
    "Select Patient ID",
    patients["patient_id"].tolist(),
    index=0
)

patient = patients[patients["patient_id"] == patient_id].iloc[0]
patient_admissions = admissions[admissions["patient_id"] == patient_id]
all_patient_events = events[events["patient_id"] == patient_id].sort_values("event_time")
unique_diagnoses = all_patient_events[all_patient_events["event_type"] == "diagnosis"]["event_name"].nunique()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Patient ID", patient_id)
col2.metric("Age / Sex", f"{int(patient['age'])} yrs / {patient['sex']}")
col3.metric("Admissions", int(patient_admissions["admission_id"].nunique()))
col4.metric("Clinical Events", len(all_patient_events))
col5.metric("Unique Diagnoses", int(unique_diagnoses))

st.divider()

# -----------------------------------------------------------------------------
# 1. Longitudinal Patient Timeline
# -----------------------------------------------------------------------------
st.subheader("1. Longitudinal Patient Timeline")
st.caption("Time-ordered clinical milestones across admissions, diagnoses, lab events, treatments, and discharge outcomes.")

filter_col1, filter_col2, filter_col3 = st.columns([2, 3, 2])

with filter_col1:
    available_types = ["All"] + sorted(all_patient_events["event_type"].unique().tolist())
    selected_type = st.selectbox("Filter by Event Type", available_types, index=0)

with filter_col2:
    search_query = st.text_input("Search events (name / details)", "")

filtered_events = all_patient_events.copy()
if selected_type != "All":
    filtered_events = filtered_events[filtered_events["event_type"] == selected_type]

if search_query.strip():
    query = search_query.strip().lower()
    filtered_events = filtered_events[
        filtered_events["event_name"].str.lower().str.contains(query, na=False)
        | filtered_events["details"].astype(str).str.lower().str.contains(query, na=False)
    ]

timeline_display_cols = [
    "event_time",
    "admission_id",
    "event_type",
    "event_name",
    "value",
    "unit",
    "status",
    "details"
]

st.dataframe(
    filtered_events[timeline_display_cols],
    use_container_width=True,
    hide_index=True
)

with filter_col3:
    csv_bytes = filtered_events[timeline_display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Timeline (CSV)",
        data=csv_bytes,
        file_name=f"{patient_id}_timeline.csv",
        mime="text/csv"
    )

# -----------------------------------------------------------------------------
# 2. Longitudinal Patient Summary
# -----------------------------------------------------------------------------
st.subheader("2. Longitudinal Patient Summary")
patient_summary_text = create_patient_summary(
    patient_id,
    patients,
    admissions,
    events
)

with st.container(border=True):
    st.text(patient_summary_text)

# -----------------------------------------------------------------------------
# 3. Temporal Knowledge Graph
# -----------------------------------------------------------------------------
st.subheader("3. Temporal Knowledge Graph")

graph_file = Path(f"outputs/graphs/{patient_id}_graph.html")
graph_already_exists = graph_file.exists()

col_graph_info, col_graph_btn = st.columns([4, 1])
with col_graph_info:
    st.caption(
        "Interactive node network visualizing longitudinal progression: "
        "🔴 Patient | 🔵 Admission | 🟣 Diagnosis | 🟠 Lab | 🟢 Treatment | ⚪ Outcome. "
        "Drag nodes to inspect temporal sequences and relations."
    )
with col_graph_btn:
    regenerate_graph = st.button(
        "🔄 Regenerate Graph",
        key=f"regen_{patient_id}",
        help="Rebuild the knowledge graph HTML for this patient"
    )

if not graph_already_exists:
    with st.spinner(f"Automatically generating Temporal Knowledge Graph for patient {patient_id}..."):
        graph_html = load_or_generate_graph(patient_id, force_regenerate=True)
        st.success(f"Temporal Knowledge Graph automatically generated and saved for {patient_id}!")
elif regenerate_graph:
    with st.spinner(f"Regenerating Temporal Knowledge Graph for patient {patient_id}..."):
        graph_html = load_or_generate_graph(patient_id, force_regenerate=True)
        st.success(f"Temporal Knowledge Graph refreshed for {patient_id}!")
else:
    graph_html = load_or_generate_graph(patient_id)

st.components.v1.html(
    graph_html,
    height=750,
    scrolling=True
)

# -----------------------------------------------------------------------------
# 4. Similar Historical Cases (Hybrid Temporal Retrieval)
# -----------------------------------------------------------------------------
st.subheader("4. Similar Historical Cases (Hybrid Temporal Retrieval)")
st.caption(
    "Cases retrieved by combining structured demographic/clinical feature similarity "
    "with longitudinal event-sequence Jaccard similarity."
)

col_top_k, col_sim_dl = st.columns([2, 5])
with col_top_k:
    top_k_val = st.selectbox("Top Similar Cases to Retrieve", [3, 5, 10], index=1)

with st.spinner(f"Computing hybrid similarity for {patient_id}..."):
    similar_cases_df = get_hybrid_similar_cases(patient_id, top_k=top_k_val)

st.dataframe(
    similar_cases_df.rename(
        columns={
            "patient_id": "Historical Patient ID",
            "hybrid_score": "Hybrid Score (Ranked)",
            "feature_score": "Feature Similarity",
            "event_sequence_score": "Sequence Jaccard Score",
            "candidate_event_count": "Total Events"
        }
    ),
    use_container_width=True,
    hide_index=True
)

with col_sim_dl:
    sim_csv_bytes = similar_cases_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Similar Cases (CSV)",
        data=sim_csv_bytes,
        file_name=f"{patient_id}_temporal_similarity.csv",
        mime="text/csv"
    )

# -----------------------------------------------------------------------------
# 5. Explainable Similar-Case Evidence (XAI)
# -----------------------------------------------------------------------------
st.subheader("5. Explainable Similar-Case Evidence")
st.write(
    "Detailed explainability breakdown showing matched diagnoses, laboratory observations, "
    "treatments, and outcomes between the current patient and retrieved historical cases."
)

all_xai_reports = []

for idx, case_row in similar_cases_df.iterrows():
    cand_id = case_row["patient_id"]
    feat_score = case_row["feature_score"]
    seq_score = case_row["event_sequence_score"]
    hyb_score = case_row["hybrid_score"]

    shared_events = get_shared_events(patient_id, cand_id, events)
    case_explanation = create_case_explanation(
        current_patient_id=patient_id,
        historical_patient_id=cand_id,
        feature_score=feat_score,
        event_sequence_score=seq_score,
        hybrid_score=hyb_score,
        events=events
    )
    all_xai_reports.append(case_explanation)

    with st.expander(
        f"🔍 Case {idx + 1}: {cand_id} — Hybrid Score: {hyb_score:.3f} (Feature: {feat_score:.3f} | Sequence: {seq_score:.3f})",
        expanded=(idx == 0)
    ):
        sub_c1, sub_c2, sub_c3, sub_c4 = st.columns(4)

        with sub_c1:
            st.markdown("**Matched Diagnoses**")
            if shared_events["diagnosis"]:
                for d in shared_events["diagnosis"]:
                    st.markdown(f"- `{d}`")
            else:
                st.caption("No identical diagnoses")

        with sub_c2:
            st.markdown("**Matched Lab Events**")
            if shared_events["lab"]:
                for lb in shared_events["lab"][:6]:
                    st.markdown(f"- `{lb}`")
                if len(shared_events["lab"]) > 6:
                    st.caption(f"+ {len(shared_events['lab']) - 6} more")
            else:
                st.caption("No identical lab events")

        with sub_c3:
            st.markdown("**Matched Treatments**")
            if shared_events["treatment"]:
                for tr in shared_events["treatment"][:6]:
                    st.markdown(f"- `{tr}`")
                if len(shared_events["treatment"]) > 6:
                    st.caption(f"+ {len(shared_events['treatment']) - 6} more")
            else:
                st.caption("No identical treatments")

        with sub_c4:
            st.markdown("**Matched Outcomes**")
            if shared_events["outcome"]:
                for outc in shared_events["outcome"]:
                    st.markdown(f"- `{outc}`")
            else:
                st.caption("No identical outcomes")

        st.markdown("**Clinical Interpretation & Reasoning**")
        st.info(
            f"Historical patient {cand_id} was retrieved with a hybrid score of {hyb_score:.3f}. "
            "Pattern overlap includes common longitudinal clinical markers and chronological "
            "event order. This evidence is provided for clinician review and does not establish "
            "a clinical diagnosis or causal equivalence."
        )

# Save XAI report for consistency with run_explainability.py
xai_report_dir = Path("outputs/reports")
xai_report_dir.mkdir(parents=True, exist_ok=True)
xai_file_path = xai_report_dir / f"{patient_id}_xai_explanations.txt"
full_xai_text = (
    f"Explainable Similar-Case Retrieval for {patient_id}\n"
    + "=" * 80
    + "\n\n"
    + ("\n\n" + "=" * 80 + "\n\n").join(all_xai_reports)
)
with open(xai_file_path, "w", encoding="utf-8") as f:
    f.write(full_xai_text)

st.download_button(
    label="📥 Download Full XAI Explanations Report (.txt)",
    data=full_xai_text.encode("utf-8"),
    file_name=f"{patient_id}_xai_explanations.txt",
    mime="text/plain"
)

# -----------------------------------------------------------------------------
# 6. Temporal Graph Evidence Path
# -----------------------------------------------------------------------------
st.subheader("6. Temporal Graph Evidence Path")
st.caption("Time-ordered evidence extracted directly from the Temporal Knowledge Graph to ground RAG reasoning.")

graph_evidence_text = get_graph_evidence(patient_id, events, max_events=12)

with st.container(border=True):
    st.text(graph_evidence_text)

# -----------------------------------------------------------------------------
# 7. Evidence-Grounded Research Summary (RAG & Local LLM)
# -----------------------------------------------------------------------------
st.subheader("7. Evidence-Grounded Research Summary")
st.write(
    "Synthesize the longitudinal timeline, graph evidence path, and retrieved similar historical "
    "cases into an evidence-grounded clinical decision-support summary using Retrieval-Augmented Generation."
)

rag_col1, rag_col2 = st.columns([3, 2])

with rag_col1:
    summary_engine = st.radio(
        "Select Generation Engine",
        [
            "⚡ Cloud API (Google Gemini - Fast)",
            "🖥️ Local LLM (Ollama - Llama 3.2:1b)",
            "📋 Deterministic Template (No LLM)"
        ],
        index=0,
        horizontal=True
    )

with rag_col2:
    generate_btn = st.button(
        "🚀 Generate Research Summary",
        type="primary",
        help="Generate a comprehensive evidence-grounded summary from retrieved data"
    )

gemini_model_choice = "gemini-3.5-flash"
if "Gemini" in summary_engine:
    cfg_col1, cfg_col2 = st.columns([3, 2])
    with cfg_col1:
        gemini_api_key_input = st.text_input(
            "Gemini API Key",
            value=st.session_state.get("gemini_api_key", os.environ.get("GEMINI_API_KEY", "")),
            type="password",
            placeholder="Enter Gemini API key",
            help="Your Google Gemini API key. Stored only in session memory or loaded from .env"
        )
        if gemini_api_key_input:
            st.session_state["gemini_api_key"] = gemini_api_key_input
    with cfg_col2:
        gemini_model_choice = st.selectbox(
            "Gemini Model",
            ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"],
            index=0,
            help="gemini-3.5-flash gives the fastest responses (~1-2s)."
        )

if generate_btn:
    with st.spinner("Compiling longitudinal evidence and generating research summary..."):
        # Format similar cases text
        similar_case_text = create_similar_cases_text(
            similar_cases_df,
            patients,
            admissions,
            events
        )

        # Build RAG prompt
        rag_prompt = build_rag_prompt(
            current_patient_summary=patient_summary_text,
            similar_cases=similar_case_text,
            graph_evidence=graph_evidence_text
        )

        output_report_dir = Path("outputs/reports")
        output_report_dir.mkdir(parents=True, exist_ok=True)
        safety_footer = (
            "\n\n---\n"
            "Research prototype only. This output is based on retrieved historical data "
            "and does not provide a diagnosis, prescription, or replacement for qualified "
            "clinical judgment and applicable clinical guidelines."
        )

        if "Gemini" in summary_engine:
            active_key = st.session_state.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY")
            if not active_key:
                st.error("⚠️ Gemini API key is missing. Please enter your key in the field above or set GEMINI_API_KEY in your .env file.")
            else:
                try:
                    llm_response = generate_with_gemini(
                        rag_prompt,
                        api_key=active_key,
                        model_name=gemini_model_choice
                    )
                    final_summary = llm_response.strip() + safety_footer
                    saved_report_file = output_report_dir / f"{patient_id}_gemini_rag_response.txt"
                    with open(saved_report_file, "w", encoding="utf-8") as f:
                        f.write(final_summary)

                    st.session_state[f"rag_summary_{patient_id}"] = final_summary
                    st.session_state[f"rag_prompt_{patient_id}"] = rag_prompt
                    st.session_state[f"rag_engine_{patient_id}"] = f"Google Gemini ({gemini_model_choice})"
                    st.success(f"Summary generated via Google Gemini (`{gemini_model_choice}`) and saved to `{saved_report_file.name}`!")

                except Exception as e:
                    st.error(f"Gemini generation failed: {e}. Falling back to deterministic template.")
                    template_summary = generate_template_response(
                        patient_id,
                        patient_summary_text,
                        graph_evidence_text,
                        similar_case_text
                    )
                    saved_report_file = output_report_dir / f"{patient_id}_rag_template_report.txt"
                    with open(saved_report_file, "w", encoding="utf-8") as f:
                        f.write("RAG PROMPT\n" + "=" * 80 + "\n" + rag_prompt + "\n\n")
                        f.write("TEMPLATE-BASED RESPONSE\n" + "=" * 80 + "\n" + template_summary)

                    st.session_state[f"rag_summary_{patient_id}"] = template_summary
                    st.session_state[f"rag_prompt_{patient_id}"] = rag_prompt
                    st.session_state[f"rag_engine_{patient_id}"] = "Deterministic Template (Fallback)"

        elif "Ollama" in summary_engine:
            try:
                llm_response = generate_with_ollama(rag_prompt, model_name="llama3.2:1b")
                final_summary = llm_response.strip() + safety_footer
                saved_report_file = output_report_dir / f"{patient_id}_ollama_rag_response.txt"
                with open(saved_report_file, "w", encoding="utf-8") as f:
                    f.write(final_summary)

                st.session_state[f"rag_summary_{patient_id}"] = final_summary
                st.session_state[f"rag_prompt_{patient_id}"] = rag_prompt
                st.session_state[f"rag_engine_{patient_id}"] = "Ollama (Llama 3.2:1b)"
                st.success(f"Summary generated via Local Ollama (`llama3.2:1b`) and saved to `{saved_report_file.name}`!")

            except Exception as e:
                st.error(f"Ollama generation failed: {e}. Falling back to deterministic template.")
                template_summary = generate_template_response(
                    patient_id,
                    patient_summary_text,
                    graph_evidence_text,
                    similar_case_text
                )
                saved_report_file = output_report_dir / f"{patient_id}_rag_template_report.txt"
                with open(saved_report_file, "w", encoding="utf-8") as f:
                    f.write("RAG PROMPT\n" + "=" * 80 + "\n" + rag_prompt + "\n\n")
                    f.write("TEMPLATE-BASED RESPONSE\n" + "=" * 80 + "\n" + template_summary)

                st.session_state[f"rag_summary_{patient_id}"] = template_summary
                st.session_state[f"rag_prompt_{patient_id}"] = rag_prompt
                st.session_state[f"rag_engine_{patient_id}"] = "Deterministic Template (Fallback)"
        else:
            template_summary = generate_template_response(
                patient_id,
                patient_summary_text,
                graph_evidence_text,
                similar_case_text
            )
            saved_report_file = output_report_dir / f"{patient_id}_rag_template_report.txt"
            with open(saved_report_file, "w", encoding="utf-8") as f:
                f.write("RAG PROMPT\n" + "=" * 80 + "\n" + rag_prompt + "\n\n")
                f.write("TEMPLATE-BASED RESPONSE\n" + "=" * 80 + "\n" + template_summary)

            st.session_state[f"rag_summary_{patient_id}"] = template_summary
            st.session_state[f"rag_prompt_{patient_id}"] = rag_prompt
            st.session_state[f"rag_engine_{patient_id}"] = "Deterministic Clinical Template"
            st.success(f"Template summary generated and saved to `{saved_report_file.name}`!")

# Render stored or generated summary
summary_key = f"rag_summary_{patient_id}"
if summary_key in st.session_state:
    st.markdown(f"**Generated via:** `{st.session_state.get(f'rag_engine_{patient_id}', 'RAG')}`")
    with st.container(border=True):
        st.markdown(st.session_state[summary_key])

    report_content = st.session_state[summary_key]
    st.download_button(
        label="📥 Download Generated Research Summary (.txt)",
        data=report_content.encode("utf-8"),
        file_name=f"{patient_id}_clinical_rag_summary.txt",
        mime="text/plain"
    )

    with st.expander("🔍 View Complete Audit RAG Evidence Prompt", expanded=False):
        st.text(st.session_state.get(f"rag_prompt_{patient_id}", ""))
else:
    st.info("Click 'Generate Research Summary' above to synthesize evidence using the selected engine.")

# -----------------------------------------------------------------------------
# 8. Research Safety Notice & Limitations
# -----------------------------------------------------------------------------
st.divider()
st.subheader("8. Research Safety Notice & Limitations")

st.warning(
    "⚠️ **Research Prototype Only:** This system uses synthetic EHR-style clinical data "
    "for academic and research demonstration. It does **not** provide medical diagnoses, "
    "prescribe medication dosages, or replace qualified clinical judgment and applicable clinical guidelines."
)

with st.container(border=True):
    st.markdown(
        """
        - **Synthetic Dataset Scope:** Patient timelines, labs, diagnoses, and outcomes are derived from synthetic records and may not reflect real-world clinical distributions or complete medical histories.
        - **Associative Similarity (Not Causal):** Hybrid similarity and sequence scores reflect pattern resemblance in historical records only; matched cases do not establish causal equivalence or treatment efficacy.
        - **LLM Grounding & Verification:** Generated summaries (via Google Gemini or local Ollama) are constrained to retrieved evidence and should always be audited against the **Complete Audit RAG Evidence Prompt** and source timeline before interpretation.
        """
    )

