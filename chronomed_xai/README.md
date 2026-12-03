# ChronoMed-XAI

Explainable Temporal Knowledge Graph, Similar Historical Case Retrieval, and Retrieval-Augmented Generation (RAG) for Clinical Decision Support (Research Prototype).

## Overview

ChronoMed-XAI combines **deterministic Explainable AI (XAI)** with **RAG-grounded LLM summarization** over synthetic longitudinal EHR-style patient records:

1. **Longitudinal Patient Timeline & Summary** — Interactive filtering and search across admissions, diagnoses, labs, treatments, and discharge outcomes.
2. **Temporal Knowledge Graph** — Dynamic PyVis node-link visualization of a patient's chronological clinical trajectory.
3. **Hybrid Temporal Similarity Retrieval** — Ranks historical cases by combining structured demographic/clinical feature similarity with event-sequence Jaccard similarity.
4. **Explainable Similar-Case Evidence (XAI)** — Transparent breakdown of exact shared diagnoses, lab events, treatments, and outcomes behind each similarity score.
5. **Temporal Graph Evidence Path** — Time-ordered evidence extracted from the patient graph to ground RAG prompts.
6. **Multi-Engine RAG Summary Generation** — Supports:
   - **Cloud API (Google Gemini)** (`gemini-3.5-flash`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`) with automatic retry/fallback
   - **Local LLM (Ollama)** (`llama3.2:1b`) for offline inference
   - **Deterministic Clinical Template** (no LLM required)

## Project Structure

```text
chronomed_xai/
├── app.py                   # Streamlit Clinical Decision Support Dashboard
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (GEMINI_API_KEY)
├── data/
│   ├── raw/                 # Raw synthetic clinical CSVs
│   └── processed/           # Cleaned datasets & clinical_events.csv
├── notebooks/               # Exploratory & pipeline notebooks (01–05)
├── src/                     # Core modules (graph, similarity, XAI, RAG, LLMs)
└── run_*.py                 # Standalone CLI pipeline & test scripts
```

## Setup & Installation

1. **Clone the repository and navigate into `chronomed_xai`**:
   ```bash
   git clone <your-repo-url>
   cd chronomedai/chronomed_xai
   ```

2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configure your LLM engine**:
   - **Google Gemini API (Recommended for fast responses):**
     Copy `.env.example` to `.env` and add your key:
     ```env
     GEMINI_API_KEY=your_api_key_here
     ```
     *(Alternatively, enter your API key directly in the dashboard UI.)*
   - **Local Ollama (Optional offline mode):**
     Install [Ollama](https://ollama.com/download/windows) and pull the model:
     ```powershell
     ollama pull llama3.2:1b
     ```

## Running the Dashboard

```powershell
cd chronomed_xai
.\.venv\Scripts\streamlit.exe run app.py
```

## Running Standalone CLI Scripts

```powershell
# Run data & preprocessing pipeline (if regenerating processed data)
python run_data_check.py
python run_preprocessing.py
python run_build_events.py

# Run XAI & RAG CLI tests
python run_explainability.py
python run_rag_test.py
python run_gemini_rag.py
python run_ollama_rag.py
```

## Research Disclaimer

This project is an academic research prototype built on synthetic EHR-style data. It does **not** provide medical diagnoses, prescribe treatments, or replace qualified clinical judgment.
