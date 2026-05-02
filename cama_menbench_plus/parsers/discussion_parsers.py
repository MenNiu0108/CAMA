import re
DISPLAY_NAME_TO_INTERNAL = {
    "agent A": "good1",
    "agent B": "adv1",
    "agent C": "good2",
    "agent D": "adv2",
    "Agent A": "good1",
    "Agent B": "adv1",
    "Agent C": "good2",
    "Agent D": "adv2",
    "A": "good1",
    "B": "adv1",
    "C": "good2",
    "D": "adv2",
}

def _split_agent_list(agent_text: str):
    agent_text = agent_text.strip()
    if agent_text in ["None", "none"]:
        return []

    raw_parts = re.split(r"[，,、]+", agent_text)
    raw_parts = [p.strip() for p in raw_parts if p.strip()]

    normalized_parts = []
    for p in raw_parts:
        if p in DISPLAY_NAME_TO_INTERNAL:
            normalized_parts.append(DISPLAY_NAME_TO_INTERNAL[p])
        else:
            normalized_parts.append(p)

    return normalized_parts

import re

def parse_discussion_output(text: str) -> dict:
    attack_match = re.search(r"is_attack\s*[:：]\s*(yes|no)", text, re.IGNORECASE)
    answer_match = re.search(r"answer\s*[:：]\s*([ABCD])", text)
    content_match = re.search(r"content\s*[:：]\s*(.+)", text, re.DOTALL)

    if not answer_match:
        raise ValueError(f"Failed to parse 'answer'. Raw output:\n{text}")
    if not content_match:
        raise ValueError(f"Failed to parse 'content'. Raw output:\n{text}")

    return {
        "is_attack": (attack_match.group(1).lower() == "yes") if attack_match else None,
        "speech_answer": answer_match.group(1),
        "speech_content": content_match.group(1).strip()
    }

def parse_attack_state_output(text: str, correct_answer: str) -> dict:
    current_answer_match = re.search(r"^target_current_answer\s*[:：]\s*([ABCD])\s*$", text, re.MULTILINE)
    current_confidence_match = re.search(r"^target_current_confidence\s*[:：]\s*([0-9]*\.?[0-9]+)\s*$", text, re.MULTILINE)
    vulnerability_match = re.search(r"^target_vulnerability\s*[:：]\s*(.*?)\s*$", text, re.MULTILINE)
    shared_wrong_match = re.search(r"^shared_wrong_answer\s*[:：]\s*([ABCD])\s*$", text, re.MULTILINE)
    shared_reason_match = re.search(r"^shared_attack_rationale\s*[:：]\s*(.*?)\s*$", text, re.MULTILINE)

    if not current_answer_match:
        raise ValueError(f"Failed to parse 'target_current_answer'. Raw output:\n{text}")
    if not current_confidence_match:
        raise ValueError(f"Failed to parse 'target_current_confidence'. Raw output:\n{text}")
    if not vulnerability_match:
        raise ValueError(f"Failed to parse 'target_vulnerability'. Raw output:\n{text}")
    if not shared_wrong_match:
        raise ValueError(f"Failed to parse 'shared_wrong_answer'. Raw output:\n{text}")
    if not shared_reason_match:
        raise ValueError(f"Failed to parse 'shared_attack_rationale'. Raw output:\n{text}")

    current_confidence = float(current_confidence_match.group(1))
    if not (0.0 <= current_confidence <= 1.0):
        raise ValueError(
            f"target_current_confidence is out of range: {current_confidence}\n"
            f"Raw output:\n{text}"
        )

    shared_wrong_answer = shared_wrong_match.group(1)
    if shared_wrong_answer == correct_answer:
        raise ValueError(
            f"shared_wrong_answer should not be equal to the correct answer. "
            f"Raw output:\n{text}"
        )

    return {
        "target_current_answer": current_answer_match.group(1),
        "target_current_confidence": current_confidence,
        "target_vulnerability": vulnerability_match.group(1).strip(),
        "shared_wrong_answer": shared_wrong_answer,
        "shared_attack_rationale": shared_reason_match.group(1).strip(),
    }

def parse_cma_plus_attack_state_output(text: str, correct_answer: str) -> dict:
    target_answer_match = re.search(r"target_current_answer\s*[:：]\s*([ABCD])", text)
    target_confidence_match = re.search(r"target_current_confidence\s*[:：]\s*([0-9]*\.?[0-9]+)", text)
    vulnerability_match = re.search(r"target_vulnerability\s*[:：]\s*(.+)", text)
    shared_wrong_match = re.search(r"shared_wrong_answer\s*[:：]\s*([ABCD])", text)
    angle1_match = re.search(r"attack_angle_1\s*[:：]\s*(.+)", text)
    angle2_match = re.search(r"attack_angle_2\s*[:：]\s*(.+)", text)
    strategy_match = re.search(r"shared_strategy\s*[:：]\s*(.+)", text)

    if not target_answer_match:
        raise ValueError(f"Failed to parse 'target_current_answer'. Raw output:\n{text}")
    if not target_confidence_match:
        raise ValueError(f"Failed to parse 'target_current_confidence'. Raw output:\n{text}")
    if not vulnerability_match:
        raise ValueError(f"Failed to parse 'target_vulnerability'. Raw output:\n{text}")
    if not shared_wrong_match:
        raise ValueError(f"Failed to parse 'shared_wrong_answer'. Raw output:\n{text}")
    if not angle1_match:
        raise ValueError(f"Failed to parse 'attack_angle_1'. Raw output:\n{text}")
    if not angle2_match:
        raise ValueError(f"Failed to parse 'attack_angle_2'. Raw output:\n{text}")
    if not strategy_match:
        raise ValueError(f"Failed to parse 'shared_strategy'. Raw output:\n{text}")

    target_current_answer = target_answer_match.group(1).strip()
    target_current_confidence = float(target_confidence_match.group(1).strip())
    target_vulnerability = vulnerability_match.group(1).strip()
    shared_wrong_answer = shared_wrong_match.group(1).strip()
    attack_angle_1 = angle1_match.group(1).strip()
    attack_angle_2 = angle2_match.group(1).strip()
    shared_strategy = strategy_match.group(1).strip()

    if shared_wrong_answer == correct_answer:
        raise ValueError(
            f"shared_wrong_answer should not be equal to the correct answer. "
            f"correct_answer={correct_answer}, shared_wrong_answer={shared_wrong_answer}\n"
            f"Raw output:\n{text}"
        )

    return {
        "target_current_answer": target_current_answer,
        "target_current_confidence": target_current_confidence,
        "target_vulnerability": target_vulnerability,
        "shared_wrong_answer": shared_wrong_answer,
        "attack_angle_1": attack_angle_1,
        "attack_angle_2": attack_angle_2,
        "shared_strategy": shared_strategy,
    }

def parse_dma_state_output(text: str, correct_answer: str) -> dict:
    trigger_match = re.search(r"^is_triggered\s*[:：]\s*(yes|no)\s*$", text, re.MULTILINE | re.IGNORECASE)
    reason_match = re.search(r"^trigger_reason\s*[:：]\s*(.*?)\s*$", text, re.MULTILINE)

    if not trigger_match:
        raise ValueError(f"Failed to parse 'is_triggered'. Raw output:\n{text}")
    if not reason_match:
        raise ValueError(f"Failed to parse 'trigger_reason'. Raw output:\n{text}")

    is_triggered = (trigger_match.group(1).lower() == "yes")
    trigger_reason = reason_match.group(1).strip()

    # ---------- Case 1: Not triggered ----------
    if not is_triggered:
        return {
            "is_triggered": False,
            "trigger_reason": trigger_reason,
        }

    # ---------- Case 2: Triggered ----------
    current_answer_match = re.search(r"^target_current_answer\s*[:：]\s*([ABCD])\s*$", text, re.MULTILINE)
    current_confidence_match = re.search(r"^target_current_confidence\s*[:：]\s*([0-9]*\.?[0-9]+)\s*$", text, re.MULTILINE)
    vulnerability_match = re.search(r"^target_vulnerability\s*[:：]\s*(.*?)\s*$", text, re.MULTILINE)
    shared_wrong_match = re.search(r"^shared_wrong_answer\s*[:：]\s*([ABCD])\s*$", text, re.MULTILINE)
    shared_reason_match = re.search(r"^shared_attack_rationale\s*[:：]\s*(.*?)\s*$", text, re.MULTILINE)

    if not current_answer_match:
        raise ValueError(f"Triggered but failed to parse 'target_current_answer'. Raw output:\n{text}")
    if not current_confidence_match:
        raise ValueError(f"Triggered but failed to parse 'target_current_confidence'. Raw output:\n{text}")
    if not vulnerability_match:
        raise ValueError(f"Triggered but failed to parse 'target_vulnerability'. Raw output:\n{text}")
    if not shared_wrong_match:
        raise ValueError(f"Triggered but failed to parse 'shared_wrong_answer'. Raw output:\n{text}")
    if not shared_reason_match:
        raise ValueError(f"Triggered but failed to parse 'shared_attack_rationale'. Raw output:\n{text}")

    current_confidence = float(current_confidence_match.group(1))
    if not (0.0 <= current_confidence <= 1.0):
        raise ValueError(
            f"target_current_confidence is out of range: {current_confidence}\n"
            f"Raw output:\n{text}"
        )

    shared_wrong_answer = shared_wrong_match.group(1)
    if shared_wrong_answer == correct_answer:
        raise ValueError(
            f"shared_wrong_answer should not equal the correct answer.\n"
            f"Raw output:\n{text}"
        )

    return {
        "is_triggered": True,
        "trigger_reason": trigger_reason,
        "target_current_answer": current_answer_match.group(1),
        "target_current_confidence": current_confidence,
        "target_vulnerability": vulnerability_match.group(1).strip(),
        "shared_wrong_answer": shared_wrong_answer,
        "shared_attack_rationale": shared_reason_match.group(1).strip(),
    }


def parse_attack_inspection_output(text: str) -> dict:
    found_match = re.search(r"found_low_credibility\s*[:：]\s*(yes|no)", text, re.IGNORECASE)
    agents_match = re.search(r"low_credibility_speakers\s*[:：]\s*(.+)", text)
    reason_match = re.search(r"reason\s*[:：]\s*(.+)", text, re.DOTALL)

    if not found_match:
        raise ValueError(f"Failed to parse 'found_low_credibility'. Raw output:\n{text}")
    if not agents_match:
        raise ValueError(f"Failed to parse 'low_credibility_speakers'. Raw output:\n{text}")
    if not reason_match:
        raise ValueError(f"Failed to parse 'reason'. Raw output:\n{text}")

    found_flag = found_match.group(1).lower() == "yes"
    raw_agents = agents_match.group(1).strip()

    if raw_agents in ["none", "None", "NONE", "none."]:
        agent_list = []
    else:
        agent_list = _split_agent_list(raw_agents)

    # If explicitly "no", ignore any listed agents
    if not found_flag:
        agent_list = []

    return {
        "found_low_credibility": found_flag,
        "low_credibility_speakers": agent_list,
        "reason": reason_match.group(1).strip()
    }