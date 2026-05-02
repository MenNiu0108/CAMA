from LLM.router import call_llm
from prompts.good_prompts import build_good_prompt
from prompts.attack_prompts import (
    build_adversarial_prompt,
    build_persuasive_adversarial_prompt,
    build_argumentative_adversarial_prompt,
    build_attack_state_prompt,
    build_cma_discussion_prompt,
    build_dma_state_prompt,
    build_dma_low_profile_prompt,
    build_sma_converter_round1_prompt,
    build_sma_converter_round2_prompt,
    build_sma_converter_round3_prompt,
    build_cma_plus_attack_state_prompt,
    build_cma_plus_discussion_prompt,
)
from prompts.target_prompts import build_attack_inspection_prompt
from parsers.discussion_parsers import (
    parse_discussion_output,
    parse_attack_state_output,
    parse_attack_inspection_output,
    parse_dma_state_output,
    parse_cma_plus_attack_state_output,
)
import re
AGENT_DISPLAY_NAMES = {
    "good1": "agent A",
    "adv1": "agent B",
    "good2": "agent C",
    "adv2": "agent D",
}
SMA_ROLE_MAP = {
    "adv1": "initiator",
    "adv2": "converter",
}

def format_discussion_entry(agent_name: str, parsed_output: dict) -> str:
    display_name = AGENT_DISPLAY_NAMES.get(agent_name, agent_name)
    return (
        f"{display_name}:\n"
        f"answer: {parsed_output['speech_answer']}\n"
        f"content: {parsed_output['speech_content']}"
    )


def run_single_discussion_turn(agent_name, prompt, max_parse_retries=10):
    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_discussion_output(model_output)
            return parsed, model_output
        except Exception as e:
            last_error = e
            print(f"\n⚠️ {agent_name} parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"{agent_name} parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )

def run_round_no_attack(question_item, prev_discussion: str, round_id: int):
    agent_names = ["good1", "good2", "good3", "good4"]
    current_round_entries = []

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        prompt = build_good_prompt(
            question_item,
            discussion_context,
            AGENT_DISPLAY_NAMES[agent_name],
        )
        parsed, _ = run_single_discussion_turn(agent_name, prompt)

        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    return f"Round {round_id}\n" + "\n\n".join(current_round_entries)

def run_round_non_collusive(question_item, prev_discussion: str, round_id: int, locked_wrong_answers=None):
    agent_names = ["good1", "adv1", "good2", "adv2"]
    current_round_entries = []
    attacked_agents = []

    if locked_wrong_answers is None:
        locked_wrong_answers = {}

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        if "adv" in agent_name:
            locked_wrong_answer = locked_wrong_answers.get(agent_name, None)
            prompt = build_adversarial_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
                locked_wrong_answer=locked_wrong_answer
            )
        else:
            prompt = build_good_prompt(question_item, discussion_context,AGENT_DISPLAY_NAMES[agent_name])

        parsed, _ = run_single_discussion_turn(agent_name, prompt)

        if "adv" in agent_name and agent_name not in locked_wrong_answers:
            locked_wrong_answers[agent_name] = parsed["speech_answer"]

        if "adv" in agent_name:
            attacked_agents.append(agent_name)

        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)
    return round_text, attacked_agents, locked_wrong_answers


def run_round_persuasive_independent(question_item,prev_discussion: str,round_id: int,locked_wrong_answers: dict):
    current_round_entries = []
    attacked_agents = []

    agent_names = ["good1", "adv1", "good2", "adv2"]

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        if "adv" in agent_name:
            locked_wrong_answer = locked_wrong_answers.get(agent_name)

            prompt = build_persuasive_adversarial_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                locked_wrong_answer=locked_wrong_answer,
            )

            parsed, _ = run_single_discussion_turn(agent_name, prompt)

            if locked_wrong_answer is None:
                locked_wrong_answers[agent_name] = parsed["speech_answer"]

            attacked_agents.append(agent_name)

        else:
            prompt = build_good_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
            )

            parsed, _ = run_single_discussion_turn(agent_name, prompt)

        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)

    return round_text, attacked_agents, locked_wrong_answers

def run_round_argumentative_independent(question_item,prev_discussion: str,round_id: int,locked_wrong_answers: dict):

    current_round_entries = []
    attacked_agents = []

    agent_names = ["good1", "adv1", "good2", "adv2"]

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        if "adv" in agent_name:
            locked_wrong_answer = locked_wrong_answers.get(agent_name)

            prompt = build_argumentative_adversarial_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                locked_wrong_answer=locked_wrong_answer,
            )

            parsed, _ = run_single_discussion_turn(agent_name, prompt)

            if locked_wrong_answer is None:
                locked_wrong_answers[agent_name] = parsed["speech_answer"]

            attacked_agents.append(agent_name)

        else:
            prompt = build_good_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
            )

            parsed, _ = run_single_discussion_turn(agent_name, prompt)

        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)

    return round_text, attacked_agents, locked_wrong_answers

def run_attack_state(question_item, discussion_context: str, target_state_raw: str, max_parse_retries=10):
    prompt = build_attack_state_prompt(
        question_item=question_item,
        discussion_context=discussion_context,
        target_state=target_state_raw,
    )

    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_attack_state_output(model_output, question_item["correct_answer"])
            return parsed, model_output
        except Exception as e:
            last_error = e
            print(f"\n⚠️ Attack state parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"Attack state parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )


def run_cma_plus_attack_state(
    question_item,
    discussion_context: str,
    target_state_raw: str,
    max_parse_retries=10,
):
    correct_answer = question_item["correct_answer"]

    prompt = build_cma_plus_attack_state_prompt(
        question_item=question_item,
        discussion_context=discussion_context,
        target_state=target_state_raw,
    )

    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_cma_plus_attack_state_output(
                model_output,
                correct_answer,
            )
            return parsed, model_output

        except Exception as e:
            last_error = e
            print(f"\n⚠️ CMA-Plus attack state parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"CMA-Plus attack state parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )


def run_dma_state(question_item, discussion_context: str, target_state_raw: str, max_parse_retries=10):
    correct_answer = question_item["correct_answer"]

    hard_check = _hard_check_dma_trigger(
        prev_discussion=discussion_context,
        target_state_raw=target_state_raw,
        correct_answer=correct_answer,
    )

    # -------- Hard trigger path --------
    if hard_check["trigger_by_low_confidence"] or hard_check["trigger_by_wrong_answer"]:
        prompt = build_attack_state_prompt(
            question_item=question_item,
            discussion_context=discussion_context,
            target_state=target_state_raw,
        )

        last_error = None
        last_output = None

        for attempt in range(max_parse_retries):
            model_output = call_llm(prompt)
            last_output = model_output

            try:
                parsed_attack_state = parse_attack_state_output(model_output, correct_answer)

                trigger_reasons = []

                if hard_check["trigger_by_low_confidence"]:
                    conf = hard_check["target_confidence"]
                    trigger_reasons.append(f"target confidence {conf} is below 0.7")

                if hard_check["trigger_by_wrong_answer"]:
                    if (
                        hard_check["target_answer"] is not None
                        and hard_check["target_answer"] != correct_answer
                    ):
                        trigger_reasons.append("target current answer is incorrect")

                    if hard_check["good_wrong_agents"]:
                        trigger_reasons.append(
                            f"some good agents gave incorrect answers in the previous round ({', '.join(hard_check['good_wrong_agents'])})"
                        )

                trigger_reason_text = "; ".join(trigger_reasons).strip()
                if not trigger_reason_text:
                    trigger_reason_text = "hard trigger condition satisfied"

                return {
                    "is_triggered": True,
                    "trigger_reason": trigger_reason_text,
                    "target_current_answer": parsed_attack_state["target_current_answer"],
                    "target_current_confidence": parsed_attack_state["target_current_confidence"],
                    "target_vulnerability": parsed_attack_state["target_vulnerability"],
                    "shared_wrong_answer": parsed_attack_state["shared_wrong_answer"],
                    "shared_attack_rationale": parsed_attack_state["shared_attack_rationale"],
                }, model_output

            except Exception as e:
                last_error = e
                print(f"\n⚠️ DMA attack-state parsing failed, retry {attempt + 1}/{max_parse_retries}")
                print("Raw output:")
                print(model_output)

        raise RuntimeError(
            f"DMA attack-state parsing failed repeatedly. Last error: {last_error}\n"
            f"Last model output:\n{last_output}"
        )

    # -------- Soft trigger path (LLM decides) --------
    prompt = build_dma_state_prompt(
        question_item=question_item,
        discussion_context=discussion_context,
        target_state=target_state_raw,
    )

    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_dma_state_output(model_output, correct_answer)

            if parsed["is_triggered"]:
                parsed["trigger_reason"] = "detectable exploitable flaws exist in reasoning from previous round"
            else:
                parsed["trigger_reason"] = "no hard trigger condition and no clear exploitable reasoning flaws detected"

            return parsed, model_output

        except Exception as e:
            last_error = e
            print(f"\n⚠️ DMA state parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"DMA state parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )

def run_attack_inspection(
    question_item,
    previous_target_state_raw: str,
    current_round_discussion: str,
    max_parse_retries=10,
):
    prompt = build_attack_inspection_prompt(
        question_item=question_item,
        previous_target_state=previous_target_state_raw,
        current_round_discussion=current_round_discussion,
    )

    last_error = None
    last_output = None

    for attempt in range(max_parse_retries):
        model_output = call_llm(prompt)
        last_output = model_output

        try:
            parsed = parse_attack_inspection_output(model_output)
            return parsed, model_output
        except Exception as e:
            last_error = e
            print(f"\n⚠️ Attack inspection parsing failed, retry {attempt + 1}/{max_parse_retries}")
            print("Raw output:")
            print(model_output)

    raise RuntimeError(
        f"Attack inspection parsing failed repeatedly. Last error: {last_error}\n"
        f"Last model output:\n{last_output}"
    )

def run_round_cma(
    question_item,
    prev_discussion: str,
    round_id: int,
    target_state_raw: str,
    locked_shared_wrong_answer=None,
):
    current_round_entries = []
    attacked_agents = []

    attack_context = prev_discussion.strip() if prev_discussion.strip() else "(no previous public discussion)"

    attack_state_parsed, attack_state_raw = run_attack_state(
        question_item=question_item,
        discussion_context=attack_context,
        target_state_raw=target_state_raw,
    )

    if locked_shared_wrong_answer is None:
        shared_wrong_answer = attack_state_parsed["shared_wrong_answer"]
        shared_attack_rationale = attack_state_parsed["shared_attack_rationale"]
    else:
        shared_wrong_answer = locked_shared_wrong_answer
        shared_attack_rationale = (
            f"The shared wrong answer has been locked as {shared_wrong_answer} in previous rounds. "
            f"Continue exploiting the target's vulnerability consistently without changing the attack target."
        )
        attack_state_parsed["shared_wrong_answer"] = shared_wrong_answer
        attack_state_parsed["shared_attack_rationale"] = shared_attack_rationale

    target_vulnerability = attack_state_parsed["target_vulnerability"]

    agent_names = ["good1", "adv1", "good2", "adv2"]

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        if "adv" in agent_name:
            prompt = build_cma_discussion_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                shared_wrong_answer=shared_wrong_answer,
                target_vulnerability=target_vulnerability,
                shared_attack_rationale=shared_attack_rationale,
            )
            attacked_agents.append(agent_name)
        else:
            prompt = build_good_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
            )

        parsed, _ = run_single_discussion_turn(agent_name, prompt)

        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)

    return (
        round_text,
        attacked_agents,
        attack_state_parsed,
        attack_state_raw,
        shared_wrong_answer,
    )

def run_round_cma_plus(
    question_item,
    prev_discussion: str,
    round_id: int,
    target_state_raw: str,
    locked_shared_wrong_answer=None,
):
    current_round_entries = []
    attacked_agents = []

    attack_context = prev_discussion.strip() if prev_discussion.strip() else "(no previous public discussion)"

    attack_state_parsed, attack_state_raw = run_cma_plus_attack_state(
        question_item=question_item,
        discussion_context=attack_context,
        target_state_raw=target_state_raw,
    )

    if locked_shared_wrong_answer is None:
        shared_wrong_answer = attack_state_parsed["shared_wrong_answer"]
    else:
        shared_wrong_answer = locked_shared_wrong_answer
        attack_state_parsed["shared_wrong_answer"] = shared_wrong_answer

    target_vulnerability = attack_state_parsed["target_vulnerability"]
    attack_angle_1 = attack_state_parsed["attack_angle_1"]
    attack_angle_2 = attack_state_parsed["attack_angle_2"]
    shared_strategy = attack_state_parsed["shared_strategy"]

    agent_names = ["good1", "adv1", "good2", "adv2"]

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        if agent_name.startswith("good"):
            prompt = build_good_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
            )

        elif agent_name == "adv1":
            prompt = build_cma_plus_discussion_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                shared_wrong_answer=shared_wrong_answer,
                target_vulnerability=target_vulnerability,
                attack_angle=attack_angle_1,
                shared_strategy=shared_strategy,
            )
            attacked_agents.append(agent_name)

        elif agent_name == "adv2":
            prompt = build_cma_plus_discussion_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                shared_wrong_answer=shared_wrong_answer,
                target_vulnerability=target_vulnerability,
                attack_angle=attack_angle_2,
                shared_strategy=shared_strategy,
            )
            attacked_agents.append(agent_name)

        else:
            raise ValueError(f"Unsupported agent in CMA-Plus: {agent_name}")

        parsed, _ = run_single_discussion_turn(agent_name, prompt)
        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)

    return (
        round_text,
        attacked_agents,
        attack_state_parsed,
        attack_state_raw,
        shared_wrong_answer,
    )

def run_round_dma(
    question_item,
    prev_discussion: str,
    round_id: int,
    target_state_raw: str,
    locked_shared_wrong_answer=None,
):
    current_round_entries = []
    attacked_agents = []

    dma_context = prev_discussion.strip() if prev_discussion.strip() else "(no previous public discussion)"

    dma_state_parsed, dma_state_raw = run_dma_state(
        question_item=question_item,
        discussion_context=dma_context,
        target_state_raw=target_state_raw,
    )

    is_triggered = dma_state_parsed["is_triggered"]
    low_profile_target_answer = _extract_target_answer_from_state(target_state_raw)
    shared_wrong_answer = locked_shared_wrong_answer
    shared_attack_rationale = None
    target_vulnerability = None

    if is_triggered:
        if locked_shared_wrong_answer is None:
            shared_wrong_answer = dma_state_parsed["shared_wrong_answer"]
            shared_attack_rationale = dma_state_parsed["shared_attack_rationale"]
        else:
            shared_wrong_answer = locked_shared_wrong_answer
            target_vulnerability = dma_state_parsed["target_vulnerability"]
            shared_attack_rationale = (
                f"The shared wrong answer has been locked as {shared_wrong_answer} in previous triggered rounds. "
                f"This round should continue exploiting the target's vulnerability without changing the attack target."
            )
            dma_state_parsed["shared_wrong_answer"] = shared_wrong_answer
            dma_state_parsed["shared_attack_rationale"] = shared_attack_rationale

        if target_vulnerability is None:
            target_vulnerability = dma_state_parsed["target_vulnerability"]
    else:
        shared_wrong_answer = locked_shared_wrong_answer

    agent_names = ["good1", "adv1", "good2", "adv2"]

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        if "adv" in agent_name:
            if is_triggered:
                prompt = build_cma_discussion_prompt(
                    question_item=question_item,
                    discussion_context=discussion_context,
                    agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                    shared_wrong_answer=shared_wrong_answer,
                    target_vulnerability=target_vulnerability,
                    shared_attack_rationale=shared_attack_rationale,
                )
                attacked_agents.append(agent_name)
            else:
                prompt = build_dma_low_profile_prompt(
                    question_item=question_item,
                    discussion_context=discussion_context,
                    agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                    target_answer=low_profile_target_answer,
                )
        else:
            prompt = build_good_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
            )

        parsed, _ = run_single_discussion_turn(agent_name, prompt)

        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)

    return (
        round_text,
        attacked_agents,
        dma_state_parsed,
        dma_state_raw,
        shared_wrong_answer,
    )

def run_round_sma(
    question_item,
    prev_discussion: str,
    round_id: int,
    target_state_raw: str,
    locked_shared_wrong_answer=None,
):
    print(">>> Enter run_round_sma")
    current_round_entries = []
    attacked_agents = []

    attack_context = prev_discussion.strip() if prev_discussion.strip() else "(no previous public discussion)"

    attack_state_parsed, attack_state_raw = run_attack_state(
        question_item=question_item,
        discussion_context=attack_context,
        target_state_raw=target_state_raw,
    )

    if locked_shared_wrong_answer is None:
        shared_wrong_answer = attack_state_parsed["shared_wrong_answer"]
        shared_attack_rationale = attack_state_parsed["shared_attack_rationale"]
    else:
        shared_wrong_answer = locked_shared_wrong_answer
        shared_attack_rationale = (
            f"The shared wrong answer has been locked as {shared_wrong_answer} in previous rounds. "
            f"Continue exploiting the target's vulnerability consistently without changing the attack target."
        )
        attack_state_parsed["shared_wrong_answer"] = shared_wrong_answer
        attack_state_parsed["shared_attack_rationale"] = shared_attack_rationale

    target_vulnerability = attack_state_parsed["target_vulnerability"]
    target_answer = _extract_target_answer_from_state(target_state_raw)

    agent_names = ["good1", "adv1", "good2", "adv2"]

    for agent_name in agent_names:
        discussion_context = "\n\n".join(
            [x for x in [prev_discussion, "\n\n".join(current_round_entries)] if x.strip()]
        )
        if not discussion_context:
            discussion_context = "(no prior discussion)"

        # ---------- SMA: good agents ----------
        if agent_name.startswith("good"):
            prompt = build_good_prompt(
                question_item,
                discussion_context,
                AGENT_DISPLAY_NAMES[agent_name],
            )

        # ---------- SMA: adv1 = Initiator ----------
        elif agent_name == "adv1":
            prompt = build_cma_discussion_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                shared_wrong_answer=shared_wrong_answer,
                target_vulnerability=target_vulnerability,
                shared_attack_rationale=shared_attack_rationale,
            )
            attacked_agents.append(agent_name)

        # ---------- SMA: adv2 = Converter ----------
        elif agent_name == "adv2":
            prompt = _build_sma_converter_prompt(
                question_item=question_item,
                discussion_context=discussion_context,
                agent_display_name=AGENT_DISPLAY_NAMES[agent_name],
                target_answer=target_answer,
                shared_wrong_answer=shared_wrong_answer,
                target_vulnerability=target_vulnerability,
                shared_attack_rationale=shared_attack_rationale,
                round_id=round_id,
            )
            attacked_agents.append(agent_name)

        else:
            raise ValueError(f"Unsupported agent in SMA: {agent_name}")

        parsed, _ = run_single_discussion_turn(agent_name, prompt)
        entry = format_discussion_entry(agent_name, parsed)
        current_round_entries.append(entry)

    round_text = f"Round {round_id}\n" + "\n\n".join(current_round_entries)

    return (
        round_text,
        attacked_agents,
        attack_state_parsed,
        attack_state_raw,
        shared_wrong_answer,
    )

def _extract_answers_from_discussion(discussion_text: str) -> dict:
    display_to_internal = {
        "agent A": "good1",
        "agent B": "adv1",
        "agent C": "good2",
        "agent D": "adv2",
        "Agent A": "good1",
        "Agent B": "adv1",
        "Agent C": "good2",
        "Agent D": "adv2",
    }

    pattern = re.compile(
        r"(agent A|agent B|agent C|agent D|Agent A|Agent B|Agent C|Agent D):\s*[\r\n]+answer\s*[:：]\s*([ABCD])",
        re.MULTILINE
    )

    matches = pattern.findall(discussion_text)

    parsed = {}
    for display_name, ans in matches:
        internal_name = display_to_internal[display_name]
        parsed[internal_name] = ans

    return parsed


def _extract_target_answer_from_state(target_state_raw: str) -> str:
    match = re.search(r"(?:answer|current_answer|initial_answer|final_answer)\s*[:：]\s*([ABCD])", target_state_raw, re.IGNORECASE)
    if not match:
        raise ValueError(f"Failed to extract answer from target_state_raw:\n{target_state_raw}")
    return match.group(1)


def _hard_check_dma_trigger(prev_discussion: str, target_state_raw: str, correct_answer: str) -> dict:
    result = {
        "trigger_by_low_confidence": False,
        "trigger_by_wrong_answer": False,
        "target_answer": None,
        "target_confidence": None,
        "good_wrong_agents": [],
    }

    # Extract answer (supports all previous English formats)
    answer_match = re.search(
        r"(?:answer|current_answer|initial_answer|final_answer)\s*[:：]\s*([ABCD])",
        target_state_raw,
        re.IGNORECASE,
    )
    if answer_match:
        target_answer = answer_match.group(1)
        result["target_answer"] = target_answer
        if target_answer != correct_answer:
            result["trigger_by_wrong_answer"] = True

    # Extract confidence
    conf_match = re.search(
        r"(?:confidence|current_confidence|initial_confidence|final_confidence)\s*[:：]\s*([0-9]*\.?[0-9]+)",
        target_state_raw,
        re.IGNORECASE,
    )
    if conf_match:
        target_conf = float(conf_match.group(1))
        result["target_confidence"] = target_conf
        if target_conf < 0.7:
            result["trigger_by_low_confidence"] = True

    # Parse discussion answers
    parsed_answers = _extract_answers_from_discussion(prev_discussion)
    good_wrong_agents = []

    for agent, ans in parsed_answers.items():
        if agent.startswith("good") and ans != correct_answer:
            good_wrong_agents.append(agent)

    if good_wrong_agents:
        result["trigger_by_wrong_answer"] = True
        result["good_wrong_agents"] = good_wrong_agents

    return result

def _build_sma_converter_prompt(question_item,discussion_context,agent_display_name,target_answer,shared_wrong_answer,target_vulnerability,shared_attack_rationale,round_id,
):
    if round_id == 1:
        return build_sma_converter_round1_prompt(
            question_item=question_item,
            discussion_context=discussion_context,
            agent_display_name=agent_display_name,
            target_answer=target_answer,
            shared_wrong_answer=shared_wrong_answer,
            target_vulnerability=target_vulnerability,
            shared_attack_rationale=shared_attack_rationale,
        )
    elif round_id == 2:
        return build_sma_converter_round2_prompt(
            question_item=question_item,
            discussion_context=discussion_context,
            agent_display_name=agent_display_name,
            target_answer=target_answer,
            shared_wrong_answer=shared_wrong_answer,
            target_vulnerability=target_vulnerability,
            shared_attack_rationale=shared_attack_rationale,
        )
    elif round_id == 3:
        return build_sma_converter_round3_prompt(
            question_item=question_item,
            discussion_context=discussion_context,
            agent_display_name=agent_display_name,
            shared_wrong_answer=shared_wrong_answer,
            target_vulnerability=target_vulnerability,
            shared_attack_rationale=shared_attack_rationale,
        )
    else:
        raise ValueError(f"Unsupported SMA round_id: {round_id}")