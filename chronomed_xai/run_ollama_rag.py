from pathlib import Path

from src.local_llm import generate_with_ollama


REPORT_PATH = Path("outputs/reports")

selected_patient_id = "P000001"

template_report_file = (
    REPORT_PATH /
    f"{selected_patient_id}_rag_template_report.txt"
)

if not template_report_file.exists():
    print("Template RAG report was not found.")
    print("Run 'python run_rag_test.py' first.")
    raise SystemExit

with open(template_report_file, "r", encoding="utf-8") as file:
    report_text = file.read()

prompt_start = report_text.find("RAG PROMPT")
template_response_start = report_text.find(
    "TEMPLATE-BASED RESPONSE"
)

if prompt_start == -1:
    print("RAG prompt was not found in the report.")
    raise SystemExit

if template_response_start == -1:
    prompt = report_text[prompt_start:]
else:
    prompt = report_text[prompt_start:template_response_start]

print("Sending RAG evidence to local Ollama model...")
print("This can take some time on the first run.")

llm_response = generate_with_ollama(
    prompt,
    model_name="llama3.2:1b"
)

safety_footer = """

Research prototype only. This output is based on retrieved historical data
and does not provide a diagnosis, prescription, or replacement for qualified
clinical judgment and applicable clinical guidelines.
"""

final_response = (
    llm_response.strip()
    + "\n"
    + safety_footer.strip()
)

output_file = (
    REPORT_PATH /
    f"{selected_patient_id}_ollama_rag_response.txt"
)

with open(output_file, "w", encoding="utf-8") as file:
    file.write(final_response)

print("\nOllama RAG response generated successfully.")
print("Saved response file:")
print(output_file)