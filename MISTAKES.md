# What went wrong in the chain-of-thought answers?

We labelled all 580 chain-of-thought (CoT) answers the scorer marked wrong across six models, each tested on 300 GSM8K and 300 SVAMP questions.
We counted 462 real model mistakes, most often a misunderstanding of the question (199 of 462, or 43%).
The other 118 answers (20%) were not clearly the model's fault (89 involved unclear questions or wrong gold answers and 29 were correct answers the scorer missed).
This affected 49 of 458 wrong answers (11%) for the small models (3B, 4B, 8B) and 69 of 122 (57%) for the large models (27B, 70B, 72B).

## The seven labels

The first five labels come from [Wei et al. (2022), Appendix D.2](https://arxiv.org/abs/2201.11903).
We added the last two to flag problems with the question or the scorer.

| Plain name | Code | What it means | Count | Example |
| --- | --- | --- | ---: | --- |
| Misunderstood the question | `semantic_understanding` | The model misreads the facts or answers a different question. | 199 | SVAMP 199, Llama 3.2 3B. Josh has 1 marble left. The question asks how many more he lost than found (23 − 9 = 14). |
| One step missing | `one_step_missing` | Every step shown is correct. Adding one step gives the right answer. | 87 | GSM8K 463, Llama 3.2 3B. It finds the $3 tip but skips adding it to the $15 bill to get $18. |
| Incoherent reasoning | `incoherent` | The answer repeats itself, stops early, contradicts itself or makes a leap in logic. | 89 | GSM8K 97, Llama 3.1 8B. It says each can holds 3 tomatoes, then says the same can holds 5.33. |
| Wrong equation | `symbol_mapping` | The words are right, but an equation uses the wrong number or operation. | 51 | GSM8K 480, Llama 3.1 8B. It says to triple the yellow tubes but uses the blue count (3 × 4 instead of 3 × 3). |
| Calculation error | `calculator_error` | All equations are set up correctly. Only the arithmetic is wrong. | 36 | SVAMP 9, Llama 3.2 3B. It gives 1,650 × 87 as 143,500 instead of 143,550 oranges. |
| Question or gold answer problem | `question_problem` | The model gives a reasonable answer, but the wording is unclear or the gold answer seems wrong or needs an unusual reading. | 89 | GSM8K 454. Two people each eat 4 apples a day for 30 days. All six models say 240. The gold answer is 150. |
| Scorer missed a correct answer | `scorer_missed_it` | The model reaches the gold answer, possibly in another form or unit. The scorer reads a different number or none. | 29 | SVAMP 56, Llama 3.2 3B. It writes “The answer is 3 - 2 = 1.” The scorer reads 3. |

## Counts by model across both datasets

Run `python3 count_mistakes.py` to see these counts and the breakdown by dataset.

| Label | Llama 3.2 3B | Llama 3.1 8B | Llama 3.3 70B | Gemma 3 4B | Gemma 3 27B | Qwen 2.5 72B | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Misunderstood the question | 69 | 61 | 10 | 39 | 10 | 10 | 199 |
| One step missing | 32 | 36 | 0 | 14 | 2 | 3 | 87 |
| Incoherent reasoning | 32 | 31 | 3 | 20 | 1 | 2 | 89 |
| Wrong equation | 14 | 19 | 2 | 15 | 0 | 1 | 51 |
| Calculation error | 15 | 10 | 3 | 2 | 2 | 4 | 36 |
| Question or gold answer problem | 8 | 8 | 17 | 15 | 22 | 19 | 89 |
| Scorer missed a correct answer | 4 | 4 | 1 | 10 | 7 | 3 | 29 |

## Which mistakes did Llama 3.3 70B fix?

Llama 3.2 3B made 162 real mistakes. Llama 3.3 70B answered 138 of those questions correctly.

| Mistake by Llama 3.2 3B | Correct answers by Llama 3.3 70B |
| --- | ---: |
| Misunderstood the question | 55 of 69 |
| One step missing | 31 of 32 |
| Incoherent reasoning | 26 of 32 |
| Wrong equation | 14 of 14 |
| Calculation error | 12 of 15 |

This follows the idea of Figure 9 in the paper, which compared PaLM 62B with PaLM 540B.
The two Llamas differ in version and precision as well as size. We cannot tell how much size alone explains.

## How our results compare with the paper

The authors read 50 wrong answers from LaMDA 137B on GSM8K.
We counted only real model mistakes. Our “all others” group combines misunderstood questions and incoherent reasoning.

| Mistake | Paper, GSM8K (50) | Ours, both datasets (462) | Ours, GSM8K only (294) |
| --- | ---: | ---: | ---: |
| Calculator error only | 8% | 7.8% | 4.8% |
| Symbol mapping | 16% | 11.0% | 14.6% |
| One step missing | 22% | 18.8% | 21.4% |
| All others | 54% | 62.3% | 59.2% |

This is a rough comparison. We used different models and labelled the answers in a different way.

## How we made the labels

Codex read each question and answer and gave one label and a reason using [our prompt](prompts/label_mistakes.txt).
The scorer reads only the first number after “answer is”.
In 45 answers, the model kept writing after that sentence. We cut off the extra text and labelled those answers again.
Claude then corrected 12 labels one by one. These rows have `"labelled_by": "claude"` in [mistakes/labels.jsonl](mistakes/labels.jsonl).

Before seeing the Codex labels, Claude labelled 40 randomly chosen answers.
The two models agreed on 32 of 40 before we labelled the 45 answers again and 33 of 40 afterwards.
See [mistakes/blind_check.jsonl](mistakes/blind_check.jsonl).

## Limits

No person has checked the labels yet. Both labellers are AI models, so they can make the same mistakes.
Many cases fit more than one label, especially misunderstood questions, wrong equations and missing steps.
Small differences in counts mean little.
The `question_problem` label is a judgement. We used it at least once for 32 different questions.
Some people would accept the gold answer in some of these cases.
The accuracy table in [README.md](README.md) is unchanged. We did not remove questions or rescore answers.
