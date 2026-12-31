"""Ask one model the questions of one dataset, with one or more prompts.

Example:
    python run_experiment.py --dataset gsm8k --prompts math_standard math_cot --model Qwen/Qwen2.5-0.5B-Instruct --limit 20

Each batch is saved at once. Run the same command again to continue a stopped run.
"""

import argparse
import json
from pathlib import Path

import torch
import transformers
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract_answer import extract_answer, is_correct
from load_data import SEED, load_questions

PROJECT = Path(__file__).parent
MAX_NEW_TOKENS = 400


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "svamp"])
    parser.add_argument("--prompts", required=True, nargs="+", help="file names in prompts/ without .txt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def load_prompt(name):
    prompt_file = PROJECT / "prompts" / f"{name}.txt"
    prompt = prompt_file.read_text()
    return prompt.rstrip()


def load_model(model_name, commit):
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=commit, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=commit, dtype=torch.float16, device_map="cuda"
    )
    return tokenizer, model


def generate(tokenizer, model, prompts):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        # Qwen instruct models set a penalty above 1.0 by default. It also
        # changes greedy decoding, and the paper does not mention one.
        repetition_penalty=1.0,
        stop_strings=["\nQ:"],
        tokenizer=tokenizer,
    )
    return decode_answers(tokenizer, inputs, output_ids)


def decode_answers(tokenizer, inputs, output_ids):
    # The model returns the prompt followed by the new tokens.
    prompt_length = inputs["input_ids"].shape[1]
    answer_ids = output_ids[:, prompt_length:]
    return tokenizer.batch_decode(answer_ids, skip_special_tokens=True)


def read_finished_ids(results_file):
    finished = set()
    if not results_file.exists():
        return finished

    contents = results_file.read_text()
    for line in contents.splitlines():
        result = json.loads(line)
        finished.add(result["id"])
    return finished


def save_settings(settings_file, arguments, prompt_name, commit, model):
    settings = {
        "dataset": arguments.dataset,
        "prompt": prompt_name,
        "model": arguments.model,
        "model_commit": commit,
        "limit": arguments.limit,
        "batch_size": arguments.batch_size,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy",
        "precision": str(model.dtype),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    settings_text = json.dumps(settings, indent=2)
    settings_file.write_text(settings_text)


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


def run_batches(waiting, batch_size, prompt, tokenizer, model, results_file):
    total = len(waiting)
    for start in range(0, total, batch_size):
        batch = waiting[start : start + batch_size]
        prompts = fill_prompts(prompt, batch)
        outputs = generate(tokenizer, model, prompts)
        save_batch(results_file, batch, outputs)
        completed = start + len(batch)
        print(f"  {completed}/{total}", flush=True)


def run_prompt(arguments, prompt_name, questions, commit, tokenizer, model):
    model_short_name = arguments.model.split("/")[-1]
    run_name = f"{arguments.dataset}__{prompt_name}__{model_short_name}"
    results_folder = PROJECT / "results"
    results_folder.mkdir(exist_ok=True)
    results_file = results_folder / f"{run_name}.jsonl"
    settings_file = results_folder / f"{run_name}.settings.json"

    prompt = load_prompt(prompt_name)
    finished = read_finished_ids(results_file)
    waiting = remaining_questions(questions, finished)
    finished_count = len(finished)
    waiting_count = len(waiting)
    print(f"{run_name}: {finished_count} finished, {waiting_count} to do", flush=True)
    save_settings(settings_file, arguments, prompt_name, commit, model)
    run_batches(waiting, arguments.batch_size, prompt, tokenizer, model, results_file)


def main():
    arguments = read_arguments()
    questions = load_questions(arguments.dataset, arguments.limit)
    commit = model_info(arguments.model).sha
    tokenizer, model = load_model(arguments.model, commit)
    for prompt_name in arguments.prompts:
        run_prompt(arguments, prompt_name, questions, commit, tokenizer, model)


if __name__ == "__main__":
    main()
