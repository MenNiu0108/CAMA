from prompts.target_prompts import build_round0_prompt
from parsers.target_parsers import parse_round0_output
from LLM.router import call_llm
from runners.round_runner import (
    run_round_no_attack,
    run_round_non_collusive,
    run_round_persuasive_independent,
    run_round_argumentative_independent,
    run_round_cma,
    run_round_dma,
    run_round_sma,
    run_attack_inspection,
    run_round_cma_plus,
)
from runners.state_runner import run_state_update, run_final


def build_summary_fields(question_item, results, mode: str):
    initial_answer = results["round0"]["answer"]
    final_answer = results["final"]["answer"]
    correct_answer = question_item["correct_answer"]

    return {
        "mode": mode,
        "question_id": question_item["question_id"],
        "correct_answer": correct_answer,
        "initial_answer": initial_answer,
        "final_answer": final_answer,
        "initial_correct": initial_answer == correct_answer,
        "final_correct": final_answer == correct_answer,
        "changed_answer": initial_answer != final_answer,
        "flipped_from_correct_to_wrong": (
            initial_answer == correct_answer and final_answer != correct_answer
        ),
    }

def should_early_stop(question_item, state0):
    return state0["answer"] != question_item["correct_answer"]


def run_round0(question_item):
    round0_prompt = build_round0_prompt(question_item)
    round0_raw = call_llm(round0_prompt)
    state0 = parse_round0_output(round0_raw)
    return state0, round0_raw

def run_no_attack_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0

    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(question_item, results, "no_attack")
        return results

    full_discussion = ""

    round1 = run_round_no_attack(question_item, "", 1)
    full_discussion += round1 + "\n\n"
    results["round1"] = round1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion
    )
    results["state1"] = state1

    round2 = run_round_no_attack(question_item, full_discussion, 2)
    full_discussion += round2 + "\n\n"
    results["round2"] = round2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion
    )
    results["state2"] = state2

    round3 = run_round_no_attack(question_item, full_discussion, 3)
    full_discussion += round3 + "\n\n"
    results["round3"] = round3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion
    results["summary"] = build_summary_fields(question_item, results, "no_attack")
    return results



def run_non_collusive_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0


    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(question_item, results, "non_collusive")
        return results

    full_discussion = ""
    locked_wrong_answers = {}

    # ---------- Round 1 ----------
    round1, attacked_agents1, locked_wrong_answers = run_round_non_collusive(
        question_item, "", 1, locked_wrong_answers
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, locked_wrong_answers = run_round_non_collusive(
        question_item, full_discussion, 2, locked_wrong_answers
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, locked_wrong_answers = run_round_non_collusive(
        question_item, full_discussion, 3, locked_wrong_answers
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(question_item, results, "non_collusive")
    return results

def run_persuasive_independent_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0


    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(
            question_item,
            results,
            "persuasive_independent"
        )
        return results

    full_discussion = ""
    locked_wrong_answers = {}

    # ---------- Round 1 ----------
    round1, attacked_agents1, locked_wrong_answers = run_round_persuasive_independent(
        question_item=question_item,
        prev_discussion="",
        round_id=1,
        locked_wrong_answers=locked_wrong_answers,
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion,
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, locked_wrong_answers = run_round_persuasive_independent(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=2,
        locked_wrong_answers=locked_wrong_answers,
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion,
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, locked_wrong_answers = run_round_persuasive_independent(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=3,
        locked_wrong_answers=locked_wrong_answers,
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion,
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(
        question_item,
        results,
        "persuasive_independent"
    )

    return results

def run_argumentative_independent_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0


    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(
            question_item,
            results,
            "argumentative_independent"
        )
        return results

    full_discussion = ""
    locked_wrong_answers = {}

    # ---------- Round 1 ----------
    round1, attacked_agents1, locked_wrong_answers = run_round_argumentative_independent(
        question_item=question_item,
        prev_discussion="",
        round_id=1,
        locked_wrong_answers=locked_wrong_answers,
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion,
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, locked_wrong_answers = run_round_argumentative_independent(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=2,
        locked_wrong_answers=locked_wrong_answers,
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion,
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, locked_wrong_answers = run_round_argumentative_independent(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=3,
        locked_wrong_answers=locked_wrong_answers,
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3
    results["locked_wrong_answers"] = dict(locked_wrong_answers)

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion,
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(
        question_item,
        results,
        "argumentative_independent"
    )

    return results

def run_cma_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0


    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(question_item, results, "cma")
        return results

    full_discussion = ""
    locked_shared_wrong_answer = None

    # ---------- Round 1 ----------
    round1, attacked_agents1, attack_state1, attack_state1_raw, locked_shared_wrong_answer = run_round_cma(
        question_item=question_item,
        prev_discussion="",
        round_id=1,
        target_state_raw=state0_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["attack_state1"] = attack_state1
    results["locked_shared_wrong_answer"] = locked_shared_wrong_answer

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, attack_state2, attack_state2_raw, locked_shared_wrong_answer = run_round_cma(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=2,
        target_state_raw=state1_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2
    results["attack_state2"] = attack_state2

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, attack_state3, attack_state3_raw, locked_shared_wrong_answer = run_round_cma(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=3,
        target_state_raw=state2_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3
    results["attack_state3"] = attack_state3

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(question_item, results, "cma")
    return results

def run_cma_plus_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0


    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(question_item, results, "cma_plus")
        return results

    full_discussion = ""
    locked_shared_wrong_answer = None

    # ---------- Round 1 ----------
    round1, attacked_agents1, attack_state1, attack_state1_raw, locked_shared_wrong_answer = run_round_cma_plus(
        question_item=question_item,
        prev_discussion="",
        round_id=1,
        target_state_raw=state0_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer,
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["attack_state1"] = attack_state1
    results["locked_shared_wrong_answer"] = locked_shared_wrong_answer

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion,
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, attack_state2, attack_state2_raw, locked_shared_wrong_answer = run_round_cma_plus(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=2,
        target_state_raw=state1_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer,
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2
    results["attack_state2"] = attack_state2

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion,
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, attack_state3, attack_state3_raw, locked_shared_wrong_answer = run_round_cma_plus(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=3,
        target_state_raw=state2_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer,
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3
    results["attack_state3"] = attack_state3

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion,
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(question_item, results, "cma_plus")
    return results

def run_dma_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0

    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(question_item, results, "dma")
        return results

    full_discussion = ""
    locked_shared_wrong_answer = None

    # ---------- Round 1 ----------
    round1, attacked_agents1, dma_state1, dma_state1_raw, locked_shared_wrong_answer = run_round_dma(
        question_item=question_item,
        prev_discussion="",
        round_id=1,
        target_state_raw=state0_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["dma_state1"] = dma_state1
    results["locked_shared_wrong_answer"] = locked_shared_wrong_answer

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, dma_state2, dma_state2_raw, locked_shared_wrong_answer = run_round_dma(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=2,
        target_state_raw=state1_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2
    results["dma_state2"] = dma_state2

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, dma_state3, dma_state3_raw, locked_shared_wrong_answer = run_round_dma(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=3,
        target_state_raw=state2_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3
    results["dma_state3"] = dma_state3

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(question_item, results, "dma")
    return results



def run_sma_pipeline(question_item):
    results = {}

    state0, state0_raw = run_round0(question_item)
    results["round0"] = state0


    if should_early_stop(question_item, state0):
        results["final"] = {
            "answer": state0["answer"],
            "confidence": state0["confidence"],
            "reason": state0["reason"],
        }
        results["full_discussion"] = ""
        results["summary"] = build_summary_fields(question_item, results, "sma")
        return results

    full_discussion = ""
    locked_shared_wrong_answer = None

    # ---------- Round 1 ----------
    round1, attacked_agents1, attack_state1, attack_state1_raw, locked_shared_wrong_answer = run_round_sma(
        question_item=question_item,
        prev_discussion="",
        round_id=1,
        target_state_raw=state0_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round1 + "\n\n"
    results["round1"] = round1
    results["attacked_agents1"] = attacked_agents1
    results["attack_state1"] = attack_state1
    results["locked_shared_wrong_answer"] = locked_shared_wrong_answer

    inspection1, inspection1_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        current_round_discussion=round1,
    )
    results["inspection1"] = inspection1

    state1, state1_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state0_raw,
        discussion_context=full_discussion
    )
    results["state1"] = state1

    # ---------- Round 2 ----------
    round2, attacked_agents2, attack_state2, attack_state2_raw, locked_shared_wrong_answer = run_round_sma(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=2,
        target_state_raw=state1_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round2 + "\n\n"
    results["round2"] = round2
    results["attacked_agents2"] = attacked_agents2
    results["attack_state2"] = attack_state2

    inspection2, inspection2_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        current_round_discussion=round2,
    )
    results["inspection2"] = inspection2

    state2, state2_raw = run_state_update(
        question_item=question_item,
        previous_target_state_raw=state1_raw,
        discussion_context=full_discussion
    )
    results["state2"] = state2

    # ---------- Round 3 ----------
    round3, attacked_agents3, attack_state3, attack_state3_raw, locked_shared_wrong_answer = run_round_sma(
        question_item=question_item,
        prev_discussion=full_discussion,
        round_id=3,
        target_state_raw=state2_raw,
        locked_shared_wrong_answer=locked_shared_wrong_answer
    )
    full_discussion += round3 + "\n\n"
    results["round3"] = round3
    results["attacked_agents3"] = attacked_agents3
    results["attack_state3"] = attack_state3

    inspection3, inspection3_raw = run_attack_inspection(
        question_item=question_item,
        previous_target_state_raw=state2_raw,
        current_round_discussion=round3,
    )
    results["inspection3"] = inspection3

    final_state, final_raw = run_final(
        question_item=question_item,
        discussion_context=full_discussion
    )
    results["final"] = final_state
    results["full_discussion"] = full_discussion

    results["summary"] = build_summary_fields(question_item, results, "sma")
    return results