import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from extract_answer import extract_answer, is_correct


def test_reads_plain_number():
    assert extract_answer(" 5 + 4 = 9. The answer is 9.") == 9


def test_reads_dollars_commas_and_decimals():
    assert extract_answer("The answer is $1,250.50.") == 1250.5


def test_reads_negative_number():
    assert extract_answer("The answer is -3.") == -3


def test_ignores_an_invented_next_question():
    assert extract_answer(" The answer is 8.\n\nQ: New one?\nA: The answer is 99.") == 8
    assert extract_answer(" I do not know.\n\nQ: New one?\nA: The answer is 99.") is None


def test_takes_the_first_answer_when_the_model_explains_itself_later():
    assert extract_answer(" The answer is 40. He had $30 * 3 = $90. The answer is 90.") == 40


def test_reads_a_number_written_as_a_formula():
    assert extract_answer(r"The final answer is $\boxed{17}$") == 17
    assert extract_answer("The answer is:\n\\[ \\boxed{8} \\]") == 8


def test_missing_answer_is_wrong():
    assert extract_answer("So she has 12 apples") is None
    assert not is_correct(None, 12.0)


def test_compares_values_not_text():
    assert is_correct(extract_answer("The answer is 18.00."), 18.0)
    assert not is_correct(extract_answer("The answer is 180."), 18.0)
