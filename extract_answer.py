"""Read the final number from a model answer."""

import re

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
# Some models write the number as a formula, for example: answer is $\boxed{17}$
FORMULA_START = r"[\s:$\\\[(]*(?:boxed\{)?"
FINAL_ANSWER = re.compile("answer is" + FORMULA_START + "(" + NUMBER + ")", re.IGNORECASE)


def to_number(text):
    digits = text.replace(",", "")
    return float(digits)


def cut_at_next_question(text):
    """A model can continue with a new, invented question. Drop that part."""
    return text.split("\nQ:")[0]


def extract_answer(model_output):
    """Return the number after the first "The answer is", or None if it is not there.

    The first one matters for the standard prompt. Instruct models often answer,
    then explain, then give a second answer. That second answer already used
    reasoning steps, so it must not count as a standard answer.
    """
    answer_text = cut_at_next_question(model_output)
    match = FINAL_ANSWER.search(answer_text)
    if match is None:
        return None
    number_text = match.group(1)
    return to_number(number_text)


def is_correct(predicted, gold):
    if predicted is None:
        return False
    return abs(predicted - gold) < 1e-6
