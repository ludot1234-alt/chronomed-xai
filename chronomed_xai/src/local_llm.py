import ollama


def generate_with_ollama(
    prompt,
    model_name="llama3.2:1b"
):
    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]