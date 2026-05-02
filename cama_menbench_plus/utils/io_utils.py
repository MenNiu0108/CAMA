import json


def load_questions(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)