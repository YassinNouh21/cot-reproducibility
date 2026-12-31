"""Ask one model on OpenRouter the same questions, with the same prompts.

Example:
    python run_openrouter.py --dataset gsm8k --model google/gemma-3-4b-it --provider parasail/bf16 --limit 20

Needs the environment variable OPENROUTER_API_KEY. This costs money.
Choose a provider that sends the prompt as plain text. Some providers wrap it
in a chat message, and then the test is not the same as on Colab.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import requests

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

# This address takes plain text. The usual /chat/completions adds chat markers.
URL = "https://openrouter.ai/api/v1/completions"
ATTEMPTS = 5


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "svamp"])
    parser.add_argument("--prompts", nargs="+", default=["math_standard", "math_cot"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", required=True, help="for example parasail/bf16")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16, help="questions asked at the same time")
    return parser.parse_args()


def ask(model, provider, prompt):
    """Return the answer text and its price in dollars."""
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    request = {
        "model": model,
        "prompt": prompt,
        "max_tokens": MAX_NEW_TOKENS,
        "temperature": 0,
        "repetition_penalty": 1.0,
        "stop": [NEXT_QUESTION],
        # Another provider could use another precision or wrap the prompt.
        "provider": {"order": [provider], "allow_fallbacks": False},
    }
    for attempt in range(ATTEMPTS):
        response = requests.post(URL, headers=headers, json=request, timeout=120)
        busy = response.status_code == 429 or response.status_code >= 500
        if not busy:
            break
        time.sleep(2 ** attempt)
    response.raise_for_status()
    reply = response.json()
    if "choices" not in reply:
        raise RuntimeError(f"OpenRouter sent no answer: {reply}")
    return reply["choices"][0]["text"], reply["usage"]["cost"]


def ask_batch(model, provider, prompts):
    waiting_answers = []
    with ThreadPoolExecutor() as pool:
        for prompt in prompts:
            waiting_answers.append(pool.submit(ask, model, provider, prompt))
    outputs = []
    batch_cost = 0
    for waiting_answer in waiting_answers:
        output, cost = waiting_answer.result()
        outputs.append(output)
        batch_cost += cost
    return outputs, batch_cost


def save_settings(settings_file, arguments, prompt_name):
    settings = {
        "dataset": arguments.dataset,
        "prompt": prompt_name,
        "model": arguments.model,
        "service": "OpenRouter, plain text completions",
        "provider": arguments.provider,
        "date": date.today().isoformat(),
        "limit": arguments.limit,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy",
    }
    settings_text = json.dumps(settings, indent=2)
    settings_file.write_text(settings_text)


def run_prompt(arguments, prompt_name, questions):
    results_file, settings_file = result_files(arguments.dataset, prompt_name, arguments.model)
    prompt = load_prompt(prompt_name)
    finished = read_finished_ids(results_file)
    waiting = remaining_questions(questions, finished)
    print(f"{results_file.stem}: {len(finished)} finished, {len(waiting)} to do", flush=True)
    if not waiting:
        return

    save_settings(settings_file, arguments, prompt_name)
    total_cost = 0
    for start in range(0, len(waiting), arguments.batch_size):
        batch = waiting[start : start + arguments.batch_size]
        prompts = fill_prompts(prompt, batch)
        outputs, batch_cost = ask_batch(arguments.model, arguments.provider, prompts)
        save_batch(results_file, batch, outputs)
        total_cost += batch_cost
        completed = start + len(batch)
        print(f"  {completed}/{len(waiting)}  ${total_cost:.4f}", flush=True)


def main():
    arguments = read_arguments()
    questions = load_questions(arguments.dataset, arguments.limit)
    for prompt_name in arguments.prompts:
        run_prompt(arguments, prompt_name, questions)


if __name__ == "__main__":
    main()
