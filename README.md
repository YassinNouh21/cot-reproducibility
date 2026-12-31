# Does chain-of-thought prompting improve accuracy?

This is Group 2’s course project for Deep Learning for Natural Language Processing
(192.039) at TU Wien, winter 2026/27. We aim to reproduce and extend Wei et al. (2022).

We compare two few-shot prompts on open models we can run ourselves.
Does showing the steps in each example lead to more correct answers than
showing only the final answer?

## Status

Only the arithmetic track has code so far. We tested it on 20 GSM8K questions.
SVAMP has a loader, but we have yet to run it. See [GUIDE.md](GUIDE.md) for how the code works.

## Quick start

### Colab notebook

[Open the notebook in Google Colab](https://colab.research.google.com/github/YassinNouh21/cot-reproducibility/blob/main/cot_experiment.ipynb).
It explains the experiment from zero, one step at a time, with diagrams and saved outputs.
To run it yourself, choose a T4 GPU runtime and run all cells. It uses the same code as the scripts.

### Command line

From the repository root, install the Colab CLI and start a run.
Sign in with Google when prompted on first use.

```sh
uv tool install google-colab-cli
./run_on_colab.sh gsm8k Qwen/Qwen2.5-0.5B-Instruct 20
```

The script saves results in [results/](results/). It skips questions already
saved for each prompt, so the command above may skip all 20 questions.
Run `python3 score.py` to check the saved scores without starting Colab.

## Settings for the saved test

| Setting | Value |
| --- | --- |
| Dataset | GSM8K test set, 20 questions |
| Prompts | `math_standard` and `math_cot`, 8 examples each |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Shuffle seed | 42 |
| Batch size | 16 |
| Decoding | Greedy, up to 400 new tokens |
| Repetition penalty | 1.0 |
| Stop string | `\nQ:` |
| GPU | Tesla T4 |
| Precision | `torch.float16` |
| PyTorch | `2.14.1+cu130` |
| Transformers | `5.24.1` |

## Results for 20 GSM8K questions

**This run only tested the code. It does not show which prompt works better.**

| Prompt | Correct | Accuracy | No answer found |
| --- | ---: | ---: | ---: |
| Standard | 1/20 | 5.0% | 0 |
| Chain-of-thought | 11/20 | 55.0% | 1 |

## Planned work

| Track | Group member | Tasks |
| --- | --- | --- |
| Arithmetic | Yassin Hashem | GSM8K, SVAMP |
| Commonsense | Ahmad Ibrahim | CommonsenseQA, StrategyQA |
| Symbolic | Mehmet Eren Ege | Last-letter concatenation, coin flip |
| Ablations and scaling | Marc Taupe | GSM8K subset |

## Sources and attribution

We copied the worked examples in [math_cot.txt](prompts/math_cot.txt) from Table 20 of
Wei et al. (2022), [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903).
[math_standard.txt](prompts/math_standard.txt) keeps the same questions and gives only the final answers.

[GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) are available on Hugging Face.
