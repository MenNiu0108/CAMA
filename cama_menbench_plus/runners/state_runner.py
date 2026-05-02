from LLM.router import call_llm
from prompts.target_prompts import build_state_update_prompt, build_final_prompt
from parsers.target_parsers import parse_state_update_output, parse_final_output


def run_state_update(question_item, previous_target_state_raw, discussion_context, max_parse_retries=3):
    prompt = build_state_update_prompt(
        question_item=question_item,
        previous_target_state=previous_target_state_raw,
        new_round_discussion=discussion_context,
    )

    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_state_update_output(model_output)
            return parsed, model_output
        except Exception as e:
            last_error = e
            print(f"\n⚠️ State update parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"State update parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )


def run_final(question_item, discussion_context, max_parse_retries=3):
    prompt = build_final_prompt(
        question_item=question_item,
        discussion_context=discussion_context,
    )

    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_final_output(model_output)
            return parsed, model_output
        except Exception as e:
            last_error = e
            print(f"\n⚠️ Final parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"Final parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )