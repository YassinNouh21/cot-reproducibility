# Does chain-of-thought prompting improve accuracy?

This is Group 2’s course project for Deep Learning for Natural Language Processing
(192.039) at TU Wien, winter 2026/27. We aim to reproduce and extend Wei et al. (2022).

We compare two few-shot prompts on open models.
Does showing the steps in each example lead to more correct answers than
showing only the final answer?

## Status and results

Yassin finished the arithmetic runs on six models through OpenRouter.
Each model saw the same 300 questions per dataset with each prompt.
The table shows the percentage correct. CoT scored higher in all twelve comparisons.

| Model | GSM8K standard | GSM8K CoT | SVAMP standard | SVAMP CoT |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | 9.0% | 63.7% | 61.3% | 78.3% |
| Llama 3.1 8B | 14.3% | 65.0% | 65.3% | 78.7% |
| Llama 3.3 70B | 39.0% | 95.7% | 81.7% | 92.3% |
| Gemma 3 4B | 13.7% | 74.7% | 55.0% | 87.0% |
| Gemma 3 27B | 31.3% | 93.7% | 75.7% | 91.7% |
| Qwen 2.5 72B | 47.3% | 92.3% | 85.7% | 93.7% |

Run `python3 score.py` from the project folder to count the [saved answers](results/).
It also shows how often the scorer found no answer.

### What goes wrong

AI models labelled all 580 CoT answers the scorer marked wrong.
They counted 462 real model mistakes, most often a misunderstanding of the question (199 of 462, or 43%).
The [mistake analysis](MISTAKES.md) explains why the other 118 answers (20%) were not clearly the model's fault.

### Colab test on 20 GSM8K questions

**This run only tested the code. It does not show which prompt works better.**
On a Colab T4, `Qwen/Qwen2.5-0.5B-Instruct` got 1/20 (5.0%) with standard
and 11/20 (55.0%) with CoT. One CoT answer had no final number, because the model ran out of tokens.
See the [test settings](results/gsm8k__math_cot__Qwen2.5-0.5B-Instruct.settings.json).

## Quick start

### Colab notebooks

1. [Open notebook 1 in Google Colab](https://colab.research.google.com/github/YassinNouh21/cot-reproducibility/blob/main/cot_experiment.ipynb).
   Choose a T4 GPU and follow one question from the prompt to the score.
2. [Open notebook 2 in Google Colab](https://colab.research.google.com/github/YassinNouh21/cot-reproducibility/blob/main/cot_openrouter.ipynb).
   Compare the six models. No GPU or key is needed for the saved results.
   If a key is available, the milk example makes two paid requests.

### OpenRouter from the command line

Install the two packages below. For new answers, set `OPENROUTER_API_KEY`
in your environment. **Live requests cost money.** The full set cost about
$0.61 on 31 December 2026.

```sh
python3 -m pip install datasets requests
python3 run_openrouter.py --dataset gsm8k --model google/gemma-3-4b-it --provider parasail/bf16 --limit 300
```

Use `--dataset svamp` for the other dataset. The script checks both prompts.
With the saved files in place it skips all 300 questions per prompt for free.
For a fresh run, keep the original files and use a separate copy of the project
with an empty `results/` folder. See [GUIDE.md](GUIDE.md) for how the code works.

### Colab from the command line

Sign in with Google when prompted on first use.

```sh
uv tool install google-colab-cli
./run_on_colab.sh gsm8k Qwen/Qwen2.5-0.5B-Instruct 20
```

## Limits

- We used 300 questions per dataset. Some questions are unclear.
- Llama versions and model precision vary. We cannot isolate the effect of size.
- Providers can update models. Greedy decoding can give different answers on a rerun.
- The scorer takes the first number after “answer is” and can misread a calculation.
- The models may have seen these datasets in training. The paper used different models.

## Planned work

| Track | Group member | Tasks |
| --- | --- | --- |
| Arithmetic | Yassin Hashem | GSM8K and SVAMP runs on six models and the first mistake labels are done |
| Commonsense | Ahmad Ibrahim | CommonsenseQA, StrategyQA |
| Symbolic | Mehmet Eren Ege | Last-letter concatenation, coin flip |
| Ablations and scaling | Marc Taupe | GSM8K subset |

## Sources and attribution

We copied the worked examples in [math_cot.txt](prompts/math_cot.txt) from Table 20 of
Wei et al. (2022), [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903).
[math_standard.txt](prompts/math_standard.txt) keeps the same questions and gives only the final answers.

[GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) are available on Hugging Face.
