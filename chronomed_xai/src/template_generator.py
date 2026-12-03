def generate_template_response(
    patient_id,
    current_summary,
    graph_evidence,
    similar_cases
):
    return f"""
RESEARCH CLINICAL DECISION-SUPPORT SUMMARY

1. Longitudinal Patient Summary

Patient ID: {patient_id}

{current_summary}

2. Important Clinical Patterns for Review

The following time-ordered events were extracted from the patient's
longitudinal EHR-style history:

{graph_evidence}

3. Similar Historical Case Observations

The following historical cases were retrieved using patient features,
clinical-event patterns, and hybrid similarity scores:

{similar_cases}

4. Evidence Used

- Current patient's longitudinal clinical-event history.
- Time-ordered evidence path from the Temporal Knowledge Graph.
- Retrieved similar historical patient cases.
- Feature similarity, event-sequence similarity, and hybrid similarity scores.

5. Limitations and Uncertainty

- Similarity scores show pattern resemblance only; they do not establish
  a clinical diagnosis or a causal relationship.
- Historical patient data cannot guarantee that the same treatment or
  outcome will apply to the current patient.
- This project uses synthetic or de-identified EHR-style data.
- Important information may be missing from the available dataset.

6. Safety Notice

This is an academic research prototype. It does not provide a medical
diagnosis, medication prescription, or replacement for qualified clinician
judgment and applicable clinical guidelines.
""".strip()