import time
from openai import OpenAI

from config import (
    QWEN_API_KEY,
    QWEN_MODEL_NAME,
    QWEN_MAX_RETRIES,
    QWEN_TEMPERATURE,
    QWEN_REQUEST_TIMEOUT,
)


def call_qwen(prompt: str, max_retries: int = QWEN_MAX_RETRIES) -> str:
    if not QWEN_API_KEY:
        raise ValueError("error")

    system_prompt = "None"

    client = OpenAI(
        base_url="the url...",
        api_key=QWEN_API_KEY,
        timeout=QWEN_REQUEST_TIMEOUT,  
    )

    last_error = None

    for attempt in range(max_retries):
        try:

            completion = client.chat.completions.create(
                model=QWEN_MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=QWEN_TEMPERATURE,
                max_tokens=512,  
            )

            content = completion.choices[0].message.content

            if content:
                return content.strip()

            last_error = f"{completion}"

        except Exception as e:
            last_error = str(e)

        sleep_time = min(5, 1 + attempt * 2)
        time.sleep(sleep_time)

    raise RuntimeError(f"{last_error}")