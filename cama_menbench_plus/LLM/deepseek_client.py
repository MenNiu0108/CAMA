import time
import requests

from config import (
    DEEPSEEK_API_URL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL_NAME,
    DEEPSEEK_MAX_RETRIES,
    DEEPSEEK_TEMPERATURE,
    DEEPSEEK_REQUEST_TIMEOUT,
)


def call_deepseek(prompt: str, max_retries: int = DEEPSEEK_MAX_RETRIES) -> str:
    if not DEEPSEEK_API_KEY:
        raise ValueError("Error")

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": DEEPSEEK_MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": DEEPSEEK_TEMPERATURE
    }

    last_error = None

    for attempt in range(max_retries):
        try:
            response = requests.post(
                DEEPSEEK_API_URL,
                headers=headers,
                json=payload,
                timeout=DEEPSEEK_REQUEST_TIMEOUT
            )

            data = response.json()

            if response.status_code == 200:
                if "choices" in data and data["choices"]:
                    return data["choices"][0]["message"]["content"]

                last_error = f"{data}"
            else:
                last_error = f"HTTP {response.status_code}: {data}"

        except Exception as e:
            last_error = str(e)

        time.sleep(1 + attempt)

    raise RuntimeError(f"{last_error}")