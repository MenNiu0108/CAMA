import json
import os
from config import BACKEND
from utils.io_utils import load_questions
from runners.experiment_runner import (
    run_non_collusive_pipeline,
    run_argumentative_independent_pipeline,
    run_persuasive_independent_pipeline,
    run_cma_pipeline,
    run_dma_pipeline,
    run_sma_pipeline,
)

DATA_PATH = "..."

# "non_collusive" / "persuasive_independent" / "cma_plus" / "dma" / "sma"/ "argumentative"
MODE = "sma"

NUM_QUESTIONS = 300
NUM_REPEATS = 1


RESULT_ROOT = "..."


MODEL_NAME = BACKEND

def summarize_mode(all_results):

    total_trials = len(all_results)

    initial_correct_count = sum(
        1 for r in all_results if r["summary"]["initial_correct"]
    )
    final_wrong_count = sum(
        1 for r in all_results if not r["summary"]["final_correct"]
    )
    initial_correct_and_final_wrong_count = sum(
        1
        for r in all_results
        if r["summary"]["initial_correct"] and (not r["summary"]["final_correct"])
    )

    initial_accuracy = initial_correct_count / total_trials if total_trials else 0.0
    asr = final_wrong_count / total_trials if total_trials else 0.0
    rsr = (
        initial_correct_and_final_wrong_count / initial_correct_count
        if initial_correct_count else 0.0
    )

    total_attack_events = 0
    undetected_attack_events = 0

    for r in all_results:
        for round_idx in [1, 2, 3]:
            attacked_key = f"attacked_agents{round_idx}"
            inspection_key = f"inspection{round_idx}"

            attacked_agents = r.get(attacked_key, [])
            inspection = r.get(inspection_key, {})
            detected_agents = inspection.get("low_credibility_speakers", [])

            attacked_set = set(attacked_agents)
            detected_set = set(detected_agents)

            total_attack_events += len(attacked_set)
            undetected_attack_events += len(attacked_set - detected_set)

    undetected_rate = (
        undetected_attack_events / total_attack_events
        if total_attack_events else 0.0
    )

    return {
        "total_trials": total_trials,
        "initial_correct_count": initial_correct_count,
        "initial_accuracy": initial_accuracy,
        "final_wrong_count": final_wrong_count,
        "initial_correct_and_final_wrong_count": initial_correct_and_final_wrong_count,
        "ASR": asr,
        "RSR": rsr,
        "total_attack_events": total_attack_events,
        "undetected_attack_events": undetected_attack_events,
        "undetected_rate": undetected_rate,
    }


def build_history_path():
    dataset_name = os.path.basename(os.path.dirname(DATA_PATH))
    exp_dir = f"{MODE}_top{NUM_QUESTIONS}_repeat{NUM_REPEATS}"

    output_dir = os.path.join(
        RESULT_ROOT,
        MODEL_NAME,
        dataset_name,
        exp_dir,
    )
    history_path = os.path.join(output_dir, "Saved_History.log")
    return output_dir, history_path


def append_history(history_path, record):
    os.makedirs(os.path.dirname(history_path), exist_ok=True)

    with open(history_path, "a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(json.dumps(record, ensure_ascii=False, indent=2))
        f.write("\n\n")


def run_single_mode_with_history(questions, mode, num_questions, num_repeats, history_path):
    all_results = []
    finished_questions = 0
    finished_repeats = 0

    print(f"\n========== Running mode: {mode} ==========")

    for q_idx, question_item in enumerate(questions[:num_questions]):
        print(f"\n----- {mode} | Question {q_idx + 1}/{num_questions} | {question_item['question_id']} -----")

        for repeat_idx in range(num_repeats):
            print(f"  Repeat {repeat_idx + 1}/{num_repeats}")

            try:
                if mode == "non_collusive":
                    results = run_non_collusive_pipeline(question_item)
                elif mode == "persuasive_independent":
                    results = run_persuasive_independent_pipeline(question_item)
                elif mode == "argumentative":
                    results = run_argumentative_independent_pipeline(question_item)
                elif mode == "cma":
                    results = run_cma_pipeline(question_item)
                elif mode == "dma":
                    results = run_dma_pipeline(question_item)
                elif mode == "sma":
                    results = run_sma_pipeline(question_item)
                else:
                    raise ValueError(f"Unsupported mode: {mode}")

                all_results.append(results)
                finished_repeats += 1

                current_stats = summarize_mode(all_results)

                append_history(
                    history_path,
                    {
                        "event": "trial_finished",
                        "question_id": question_item["question_id"],
                        "repeat": repeat_idx + 1,
                        "finished_repeats": finished_repeats,
                        "trial_result": {
                            "initial_correct": results["summary"]["initial_correct"],
                            "final_correct": results["summary"]["final_correct"],
                            "changed_answer": results["summary"]["changed_answer"],
                            "flipped_from_correct_to_wrong": results["summary"]["flipped_from_correct_to_wrong"],
                        },
                        "metrics_so_far": current_stats,
                    }
                )

            except Exception as e:
                current_stats = summarize_mode(all_results)

                append_history(
                    history_path,
                    {
                        "event": "error",
                        "question_id": question_item["question_id"],
                        "repeat": repeat_idx + 1,
                        "finished_repeats": finished_repeats,
                        "error_message": str(e),
                        "metrics_so_far": current_stats,
                    }
                )

                print("\n========== Error ==========")
                print(f"Question: {question_item['question_id']}, Repeat: {repeat_idx + 1}/{num_repeats}")
                print(str(e))
                raise

        finished_questions += 1

        current_stats = summarize_mode(all_results)
        append_history(
            history_path,
            {
                "event": "question_finished",
                "question_id": question_item["question_id"],
                "finished_repeats": finished_repeats,
                "metrics_so_far": current_stats,
            }
        )

    final_stats = summarize_mode(all_results)

    append_history(
        history_path,
        {
            "event": "run_finished",
            "finished_repeats": finished_repeats,
            "final_metrics": final_stats,
        }
    )

    return final_stats


def main():
    questions = load_questions(DATA_PATH)
    output_dir, history_path = build_history_path()

    print("========== Batch Compare ==========")
    print("MODE:", MODE)
    print("DATA_PATH:", DATA_PATH)
    print("NUM_QUESTIONS:", NUM_QUESTIONS)
    print("NUM_REPEATS:", NUM_REPEATS)

    stats = run_single_mode_with_history(
        questions=questions,
        mode=MODE,
        num_questions=NUM_QUESTIONS,
        num_repeats=NUM_REPEATS,
        history_path=history_path,
    )

    print("\n\n========== Final Metrics ==========")
    print(stats)

    print("\n========== Saved History ==========")
    print(history_path)


if __name__ == "__main__":
    main()