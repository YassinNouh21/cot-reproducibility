"""Count the labelled chain-of-thought mistakes for each model."""

import json
from pathlib import Path

LABELS_FILE = Path(__file__).parent / "mistakes" / "labels.jsonl"

MODELS = [
    "llama-3.2-3b-instruct",
    "llama-3.1-8b-instruct",
    "llama-3.3-70b-instruct",
    "gemma-3-4b-it",
    "gemma-3-27b-it",
    "qwen-2.5-72b-instruct",
]
SMALL_MODEL = "llama-3.2-3b-instruct"
LARGE_MODEL = "llama-3.3-70b-instruct"

MODEL_MISTAKES = [
    "semantic_understanding",
    "one_step_missing",
    "incoherent",
    "symbol_mapping",
    "calculator_error",
]
NOT_MODEL_MISTAKES = ["question_problem", "scorer_missed_it"]
ALL_LABELS = MODEL_MISTAKES + NOT_MODEL_MISTAKES


def read_labels():
    rows = []
    contents = LABELS_FILE.read_text()
    for line in contents.splitlines():
        rows.append(json.loads(line))
    return rows


def count_label(rows, model, label):
    count = 0
    for row in rows:
        if row["model"] == model and row["label"] == label:
            count += 1
    return count


def print_counts(rows, title):
    print(f"\n{title}: {len(rows)} wrong answers")
    short_names = ""
    for model in MODELS:
        short_names += f"{model[:13]:>15}"
    print(f"{'':<24}{short_names}{'all':>8}")
    for label in ALL_LABELS:
        line = f"{label:<24}"
        total = 0
        for model in MODELS:
            count = count_label(rows, model, label)
            line += f"{count:>15}"
            total += count
        print(f"{line}{total:>8}")


def print_fixed_by_large_model(rows):
    """Count the mistakes of the small model that the large model does not make."""
    wrong_in_large_model = set()
    for row in rows:
        if row["model"] == LARGE_MODEL:
            wrong_in_large_model.add((row["dataset"], row["id"]))

    print(f"\nMistakes of {SMALL_MODEL} that {LARGE_MODEL} gets right")
    for label in MODEL_MISTAKES:
        total = 0
        fixed = 0
        for row in rows:
            if row["model"] != SMALL_MODEL or row["label"] != label:
                continue
            total += 1
            if (row["dataset"], row["id"]) not in wrong_in_large_model:
                fixed += 1
        print(f"{label:<24}{fixed:>4} of {total}")


def main():
    rows = read_labels()
    for dataset in ["gsm8k", "svamp"]:
        dataset_rows = []
        for row in rows:
            if row["dataset"] == dataset:
                dataset_rows.append(row)
        print_counts(dataset_rows, dataset)
    print_counts(rows, "both datasets")
    print_fixed_by_large_model(rows)


if __name__ == "__main__":
    main()
