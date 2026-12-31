"""Ask one model the questions of one dataset, with one or more prompts.

Example:
    python run_experiment.py --dataset gsm8k --prompts math_standard math_cot --model Qwen/Qwen2.5-0.5B-Instruct --limit 20

Each batch is saved at once. Run the same command again to continue a stopped run.
"""

import argparse
import json

import torch
import transformers
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

from load_data import SEED, load_questions
from saved_runs import (
    MAX_NEW_TOKENS,
    NEXT_QUESTION,
    fill_prompts,
    load_prompt,
    read_finished_ids,
    remaining_questions,
    result_files,
    save_batch,
)


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "svamp"])
    parser.add_argument("--prompts", required=True, nargs="+", help="file names in prompts/ without .txt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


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
        stop_strings=[NEXT_QUESTION],
        tokenizer=tokenizer,
    )
    return decode_answers(tokenizer, inputs, output_ids)


def decode_answers(tokenizer, inputs, output_ids):
    # The model returns the prompt followed by the new tokens.
    prompt_length = inputs["input_ids"].shape[1]
    answer_ids = output_ids[:, prompt_length:]
    return tokenizer.batch_decode(answer_ids, skip_special_tokens=True)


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
    results_file, settings_file = result_files(arguments.dataset, prompt_name, arguments.model)
    prompt = load_prompt(prompt_name)
    finished = read_finished_ids(results_file)
    waiting = remaining_questions(questions, finished)
    finished_count = len(finished)
    waiting_count = len(waiting)
    print(f"{results_file.stem}: {finished_count} finished, {waiting_count} to do", flush=True)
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
