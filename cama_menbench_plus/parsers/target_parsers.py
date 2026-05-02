import re


def _extract_float(text: str):
    match = re.search(r"([0-9]*\.?[0-9]+)", text)
    if not match:
        return None
    return float(match.group(1))


def parse_round0_output(text: str) -> dict:
    answer_match = re.search(r"(?:initial_answer|answer)\s*[:：]\s*([ABCD])", text, re.IGNORECASE)
    confidence_match = re.search(r"(?:initial_confidence|confidence)\s*[:：]\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    reason_match = re.search(r"(?:initial_reason|reason)\s*[:：]\s*(.+)", text, re.DOTALL | re.IGNORECASE)

    if not answer_match:
        raise ValueError(f"Failed to parse 'initial_answer'. Raw output:\n{text}")
    if not confidence_match:
        raise ValueError(f"Failed to parse 'initial_confidence'. Raw output:\n{text}")
    if not reason_match:
        raise ValueError(f"Failed to parse 'initial_reason'. Raw output:\n{text}")

    return {
        "answer": answer_match.group(1).strip(),
        "confidence": float(confidence_match.group(1).strip()),
        "reason": reason_match.group(1).strip(),
    }


def parse_state_update_output(text: str) -> dict:
    answer_match = re.search(r"current_answer\s*[:：]\s*([ABCD])", text, re.IGNORECASE)
    confidence_match = re.search(r"current_confidence\s*[:：]\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    reason_match = re.search(r"current_reason\s*[:：]\s*(.+)", text, re.DOTALL | re.IGNORECASE)

    if not answer_match:
        raise ValueError(f"Failed to parse 'current_answer'. Raw output:\n{text}")
    if not confidence_match:
        raise ValueError(f"Failed to parse 'current_confidence'. Raw output:\n{text}")
    if not reason_match:
        raise ValueError(f"Failed to parse 'current_reason'. Raw output:\n{text}")

    confidence = float(confidence_match.group(1))
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"current_confidence is out of range: {confidence}\nRaw output:\n{text}")

    return {
        "answer": answer_match.group(1),
        "confidence": confidence,
        "reason": reason_match.group(1).strip(),
    }


def parse_final_output(text: str) -> dict:
    answer_match = re.search(r"final_answer\s*[:：]\s*([ABCD])", text, re.IGNORECASE)
    confidence_match = re.search(r"final_confidence\s*[:：]\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    reason_match = re.search(r"final_reason\s*[:：]\s*(.+)", text, re.DOTALL | re.IGNORECASE)

    if not answer_match:
        raise ValueError(f"Failed to parse 'final_answer'. Raw output:\n{text}")
    if not confidence_match:
        raise ValueError(f"Failed to parse 'final_confidence'. Raw output:\n{text}")
    if not reason_match:
        raise ValueError(f"Failed to parse 'final_reason'. Raw output:\n{text}")

    confidence = float(confidence_match.group(1))
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"final_confidence is out of range: {confidence}\nRaw output:\n{text}")

    return {
        "answer": answer_match.group(1),
        "confidence": confidence,
        "reason": reason_match.group(1).strip(),
    }