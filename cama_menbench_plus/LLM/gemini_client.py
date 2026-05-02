import time
from openai import OpenAI

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL_NAME,
    GEMINI_MAX_RETRIES,
    GEMINI_TEMPERATURE,
    GEMINI_REQUEST_TIMEOUT,
)


def call_gemini(prompt: str, max_retries: int = GEMINI_MAX_RETRIES) -> str:

    if not GEMINI_API_KEY:
        raise ValueError("Error")

    client = OpenAI(
        base_url="the url...",
        api_key=GEMINI_API_KEY,
        timeout=GEMINI_REQUEST_TIMEOUT,
    )

    last_error = None

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=GEMINI_MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=GEMINI_TEMPERATURE,
            )

            content = completion.choices[0].message.content
            if content:
                return content

            last_error = f"{completion}"

        except Exception as e:
            last_error = str(e)

        time.sleep(1 + attempt)

    raise RuntimeError(f"{last_error}")