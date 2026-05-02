from config import BACKEND


def call_llm(prompt: str) -> str:
    if BACKEND == "deepseek":
        from LLM.deepseek_client import call_deepseek
        return call_deepseek(prompt)

    elif BACKEND == "openai":
        from LLM.openai_client import call_openai
        return call_openai(prompt)

    elif BACKEND == "gemini":
        from LLM.gemini_client import call_gemini
        return call_gemini(prompt)

    elif BACKEND == "qwen":
        from LLM.qwen_client import call_qwen
        return call_qwen(prompt)

    else:
        raise ValueError(f"{BACKEND}")