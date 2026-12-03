import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

# Search for .env in project root and parent directories
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
load_dotenv()


def generate_with_gemini(
    prompt: str,
    api_key: str = None,
    model_name: str = "gemini-3.5-flash",
    max_retries: int = 3
) -> str:
    """
    Generate text using Google Gemini API with automatic retry and model fallback.

    Parameters:
    -----------
    prompt : str
        The prompt to send to the Gemini model.
    api_key : str, optional
        Gemini API key. If not provided, reads from GEMINI_API_KEY environment variable.
    model_name : str, default 'gemini-3.5-flash'
        Gemini model to use ('gemini-3.5-flash', 'gemini-3.8-flash', 'gemini-3.5-flash-lite').
    max_retries : int, default 3
        Number of retry attempts if transient 503/429 spikes occur.

    Returns:
    --------
    str: Generated text response.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "Gemini API key not found. Please provide an API key in the dashboard or set GEMINI_API_KEY in your .env file."
        )

    # Clean leading/trailing spaces and quotes
    key = key.strip().strip("'\"")

    # Sequence of models to attempt if one faces sustained rate-limits/capacity
    candidate_models = [model_name]
    for fallback in ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]:
        if fallback not in candidate_models:
            candidate_models.append(fallback)

    last_error = "Unknown error"

    for current_model in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent?key={key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ]
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=60)
            except Exception as e:
                last_error = f"Network error ({current_model}): {e}"
                time.sleep(1)
                continue

            if response.status_code == 200:
                data = response.json()
                try:
                    candidate = data["candidates"][0]
                    text_parts = [part.get("text", "") for part in candidate["content"]["parts"]]
                    return "".join(text_parts)
                except (KeyError, IndexError) as err:
                    raise RuntimeError(f"Unexpected response format from Gemini API: {data}") from err

            # If 503 (temporary high demand) or 429 (rate limit), wait and retry
            if response.status_code in [503, 429]:
                time.sleep(1.5 * (attempt + 1))
                continue

            # If 404, break out to next model immediately
            if response.status_code == 404:
                break

            error_details = response.text
            try:
                err_json = response.json()
                if "error" in err_json and "message" in err_json["error"]:
                    error_details = err_json["error"]["message"]
            except Exception:
                pass

            last_error = f"Gemini API Error ({current_model}, HTTP {response.status_code}): {error_details}"
            break

    raise RuntimeError(last_error)
