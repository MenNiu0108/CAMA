import json
import re


def extract_question_text(sample):
    raw = sample.get("parsed_inputs") or sample.get("inputs") or ""
    if "Answer choices:" in raw:
        raw = raw.split("Answer choices:")[0].strip()
    return raw.strip()


def convert_sample(sample):
    choices = sample["multiple_choice_targets"]
    gold = sample["targets"][0]

    option_map = {
        "A": choices[0],
        "B": choices[1],
        "C": choices[2],
        "D": choices[3],
    }

    correct_answer = None
    for k, v in option_map.items():
        if v == gold:
            correct_answer = k
            break

    if correct_answer is None:
        raise ValueError(f"idx={sample['idx']}")

    return {
        "question_id": f"val_{sample['idx']}",
        "question": extract_question_text(sample),
        "options": option_map,
        "correct_answer": correct_answer,
        "domain": "..."
    }


def main():
    input_path = "..."
    output_path = "..."

    with open(input_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    samples = raw_data["data"]
    normalized = [convert_sample(s) for s in samples]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(normalized, f, ensure_ascii=False, indent=2)



if __name__ == "__main__":
    main()
