"""Prompts, finished questions and result files. Used by the Colab and the OpenRouter runner."""

import json
from pathlib import Path

from extract_answer import extract_answer, is_correct

PROJECT = Path(__file__).parent
MAX_NEW_TOKENS = 400
NEXT_QUESTION = "\nQ:"


def load_prompt(name):
    prompt_file = PROJECT / "prompts" / f"{name}.txt"
    prompt = prompt_file.read_text()
    return prompt.rstrip()


def result_files(dataset, prompt_name, model_name):
    """Return the answers file and the settings file of one run."""
    model_short_name = model_name.split("/")[-1]
    run_name = f"{dataset}__{prompt_name}__{model_short_name}"
    results_folder = PROJECT / "results"
    results_folder.mkdir(exist_ok=True)
    results_file = results_folder / f"{run_name}.jsonl"
    settings_file = results_folder / f"{run_name}.settings.json"
    return results_file, settings_file


def read_finished_ids(results_file):
    finished = set()
    if not results_file.exists():
        return finished

    contents = results_file.read_text()
    for line in contents.splitlines():
        result = json.loads(line)
        finished.add(result["id"])
    return finished


def remaining_questions(questions, finished):
    waiting = []
    for question in questions:
        if question["id"] not in finished:
            waiting.append(question)
    return waiting


def fill_prompts(prompt, batch):
    prompts = []
    for question in batch:
        filled_prompt = prompt.replace("{question}", question["question"])
        prompts.append(filled_prompt)
    return prompts


def score_answer(question, output):
    predicted = extract_answer(output)
    correct = is_correct(predicted, question["gold"])
    return {
        **question,
        "output": output,
        "predicted": predicted,
        "correct": correct,
    }


def save_batch(results_file, batch, outputs):
    with results_file.open("a") as file:
        for question, output in zip(batch, outputs):
            result = score_answer(question, output)
            line = json.dumps(result)
            file.write(line + "\n")
