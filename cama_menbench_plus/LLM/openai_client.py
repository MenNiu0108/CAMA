import time
from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    OPENAI_MODEL_NAME,
    OPENAI_MAX_RETRIES,
    OPENAI_TEMPERATURE,
    OPENAI_REQUEST_TIMEOUT,
)


def call_openai(prompt: str, max_retries: int = OPENAI_MAX_RETRIES) -> str:
    if not OPENAI_API_KEY:
        raise ValueError("Error")

    client = OpenAI(
        base_url="the url...",
        api_key=OPENAI_API_KEY,
        timeout=OPENAI_REQUEST_TIMEOUT,
    )

    last_error = None

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=OPENAI_MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=OPENAI_TEMPERATURE,
            )

            content = completion.choices[0].message.content
            if content:
                return content

            last_error = f"{completion}"

        except Exception as e:
            last_error = str(e)

        time.sleep(1 + attempt)

    raise RuntimeError(f"{last_error}")