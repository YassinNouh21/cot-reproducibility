"""Print one line with the accuracy for each results file."""

import json
from pathlib import Path

RESULTS_FOLDER = Path(__file__).parent / "results"


def count_answers(results_file):
    total = 0
    correct = 0
    no_answer = 0
    contents = results_file.read_text()
    for line in contents.splitlines():
        result = json.loads(line)
        total += 1
        if result["correct"]:
            correct += 1
        if result["predicted"] is None:
            no_answer += 1
    return total, correct, no_answer


def main():
    print(f"{'run':<60} {'correct':>9} {'accuracy':>9} {'no answer':>10}")
    results_files = RESULTS_FOLDER.glob("*.jsonl")
    for results_file in sorted(results_files):
        total, correct, no_answer = count_answers(results_file)
        accuracy = 100 * correct / total
        print(f"{results_file.stem:<60} {correct:>4}/{total:<4} {accuracy:>8.1f}% {no_answer:>10}")


if __name__ == "__main__":
    main()
