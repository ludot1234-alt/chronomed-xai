# ChronoMed-XAI

Explainable Temporal Knowledge Graph, Similar Historical Case Retrieval, and RAG-grounded Clinical Decision Support.

The main project code, Streamlit dashboard, datasets, and documentation live inside [`chronomed_xai/`](./chronomed_xai/README.md).

## Quick Start

```powershell
cd chronomed_xai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # Add your GEMINI_API_KEY
streamlit run app.py
```

See [`chronomed_xai/README.md`](./chronomed_xai/README.md) for full architecture, CLI script usage, and local Ollama setup instructions.

