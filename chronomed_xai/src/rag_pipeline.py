def build_rag_prompt(
    current_patient_summary,
    similar_cases="",
    graph_evidence=""
):
    # Auto-detect if parameters were passed in reverse order positionally
    if "Historical Patient ID:" in str(graph_evidence) or "Feature Similarity" in str(graph_evidence):
        similar_cases, graph_evidence = graph_evidence, similar_cases
    return f"""
You are a clinical decision-support assistant for an academic research prototype.

Use only the evidence supplied below.
Do not provide a definitive diagnosis.
Do not prescribe medication doses.
Do not claim that similar historical cases prove a treatment will work.
Clearly state uncertainty and advise clinician review.

CURRENT PATIENT SUMMARY
{current_patient_summary}

TEMPORAL EVIDENCE FROM PATIENT HISTORY
{graph_evidence}

RETRIEVED SIMILAR HISTORICAL CASES
{similar_cases}

Generate the following sections:

1. Longitudinal patient summary.
2. Important temporal patterns requiring clinical review.
3. Similar-case observations.
4. Possible clinical considerations for clinician review.
5. Evidence used for each observation.
6. Data limitations and uncertainty.
"""