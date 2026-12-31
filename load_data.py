"""Load test questions as a list of {"id", "question", "gold"}."""

import random

from datasets import load_dataset

from extract_answer import to_number

SEED = 42


def load_gsm8k():
    rows = load_dataset("openai/gsm8k", "main", split="test")
    questions = []
    for row_number, row in enumerate(rows):
        answer_parts = row["answer"].split("####")
        gold_text = answer_parts[1].strip()
        question = {
            "id": row_number,
            "question": row["question"],
            "gold": to_number(gold_text),
        }
        questions.append(question)
    return questions


def load_svamp():
    rows = load_dataset("ChilleD/SVAMP", split="test")
    questions = []
    for row_number, row in enumerate(rows):
        question = {
            "id": row_number,
            "question": row["question_concat"],
            "gold": to_number(row["Answer"]),
        }
        questions.append(question)
    return questions


LOADERS = {"gsm8k": load_gsm8k, "svamp": load_svamp}


def load_questions(dataset_name, limit):
    """Shuffle with a fixed seed, then take the first ones.

    A run with 300 questions thus includes the questions of a run with 20.
    """
    loader = LOADERS[dataset_name]
    questions = loader()
    randomizer = random.Random(SEED)
    randomizer.shuffle(questions)
    return questions[:limit]
