# Comparing two ways to ask a maths question

This project asks a language model the same maths questions with two prompts.
A prompt is the text the model sees before it writes an answer.
The standard examples give just the answer. The chain-of-thought (CoT)
examples show the steps first. The code scores the first number it finds after “answer is”.

## Follow one question

This GSM8K example comes from the `Qwen/Qwen2.5-0.5B-Instruct` run in `results/`.
**The 20 questions are only a test of the code. They do not tell us which prompt is better.**

1. `load_data.py` reads question `400`. Its known answer, called `gold`, is `48.0`.

   ```text
   A glass of milk is 8 ounces of milk.  John drinks 2 glasses of milk.  If milk has 3 calories per ounce how many calories did he consume?
   ```

2. `run_experiment.py` calls `fill_prompts` from `saved_runs.py`. It puts this text in place of `{question}` in each prompt.
   Here are the saved `output` strings, including the space at the start.

   **Standard** (`prompts/math_standard.txt`)

   ```json
   " The answer is 24."
   ```

   **CoT** (`prompts/math_cot.txt`)

   ```json
   " John drank 2 * 8 = 16 ounces of milk. So he consumed 16 * 3 = 48 calories. The answer is 48."
   ```

3. `extract_answer.py` reads the number after “The answer is” and checks it against `48.0`.
   The standard row has `predicted: 24.0` and `correct: false`.
   The CoT row has `predicted: 48.0` and `correct: true`.
4. `save_batch` in `saved_runs.py` writes one row per question in each prompt's results file.
   `score.py` counts this question as correct only in the CoT file.

## What each file does

### load_data.py
`load_gsm8k` reads the number after `####`. `load_svamp` reads the `Answer` field.
Both use the test set. Each row becomes a dictionary with its original row
number (`id`), question text and numeric answer. `load_questions` picks the
loader from `LOADERS`, shuffles the list and takes the requested number.

### prompts/math_standard.txt
Each example has a `Q:` line and a short `A:` line.
The file ends with `Q: {question}` and an empty `A:` line.

### prompts/math_cot.txt
Here the example answers show the maths before giving the answer.
The last two lines follow the same pattern as the standard prompt.

### saved_runs.py
Both runners use these functions. They share a limit of 400 new tokens
and stop at `"\nQ:"`.

- `load_prompt` reads a prompt and removes trailing space and newlines.
  `fill_prompts` replaces `{question}` once for each question in a batch.
- `result_files` gives the paths for the answers and settings. The names use
  the dataset, prompt and short model name. They leave out the provider.
  Keep separate results folders if you compare providers.
- `read_finished_ids` finds the IDs already saved for that prompt.
  `remaining_questions` keeps the questions still to do.
- `score_answer` reads the prediction and checks it against the gold answer.
  `save_batch` calls it and appends one line per question to the `.jsonl` file.
  Each line holds `id`, `question`, `gold`, `output`, `predicted` and `correct`.

### run_experiment.py
- `main` reads the options and loads the questions once. It looks up the
  model version. `load_model` loads both the model and its tokenizer from that version.
- A tokenizer turns pieces of text (tokens) into numbers the model can use.
  The model runs on the GPU using 16-bit floating-point numbers.
- `run_prompt` reads one prompt, skips saved IDs and calls `save_settings`.
  The `.settings.json` file records the run options, model version, GPU and library versions.
- `run_batches` works on a group of questions at a time. It passes the filled
  prompts to `generate`, which asks for up to 400 new tokens per question.
- The model returns the input and the new tokens together. `decode_answers`
  removes the input columns and turns the new token IDs back into text.

### run_openrouter.py
- `main` loads the questions once. It uses both maths prompts by default.
  `run_prompt` checks saved IDs first. If all are present, it returns
  without using a key, spending money or changing the settings.
- For new answers, `save_settings` records the model, provider, date and run
  options. Unlike the Colab runner, it has no exact model revision.
- `ask` reads `OPENROUTER_API_KEY` from the environment. It sends one plain
  text prompt to `/completions` with temperature zero and no fallback provider.
  It retries busy or failing servers (429 or 5xx) up to five attempts in total.
  It returns the answer and its cost in dollars.
- `ask_batch` sends requests in parallel and returns the answers in input order
  with their total cost. `run_prompt` saves each batch and prints the running cost.

### Why fix the provider?
Colab gives the model plain text. Some providers add chat markers even for
plain text requests. On 31 December 2026 we tried one short prompt with
`gemma-3-4b`. Parasail counted 34 input tokens for plain text and 42 for chat.
DeepInfra counted 42 both ways, indicating it wrapped the plain text too.
We chose Parasail for this model. We keep one provider per model for both
prompts so a silent switch cannot change the format or precision.

### extract_answer.py
`cut_at_next_question` drops any new question. `extract_answer` looks for
“answer is” followed by a number. It ignores case and allows a dollar sign or a boxed number.
It reads “The answer is 18 - 4 = 14” as 18.
`to_number` removes commas and converts the text to a float.
`is_correct` accepts a difference smaller than `1e-6`. A missing match gives
`None` in Python and `null` in JSON. It counts as wrong.

### score.py
`count_answers` counts all rows, correct rows and missing answers.
`main` prints one line per `.jsonl` file in `results/`.
Accuracy is 100 times the correct count divided by the total row count.

### count_mistakes.py
`read_labels` reads `mistakes/labels.jsonl`.
`print_counts` shows how often each label occurs for each model, first for
each dataset and then for both together.
`print_fixed_by_large_model` counts how many questions Llama 3.3 70B got
right for each type of mistake Llama 3.2 3B made.

### run_on_colab.sh
This script starts a Colab T4 session. It uploads the Python files, prompts
and local results, then runs `colab_job.py`. At the end it downloads the
results and stops the session, also when the run failed.

### colab_job.py
`run` prints each command's output and exits if the command fails.
The script unpacks the upload, passes `DATASET`, `MODEL`, `LIMIT` and `PROMPTS`
to the runner and runs the scorer.

### requirements.txt
This lists the Python packages for running the experiment.

### tests/test_extract_answer.py
The tests check number formats, extra questions, repeated answers,
missing answers and comparisons. They do not load a model.

## Why it is done this way

- **Left padding.** Inputs in a batch need the same width. Adding filler on
  the left keeps the last real token at the right edge for every question.
- **Greedy decoding.** With `do_sample=False`, the model picks the highest
  scoring next token at each step. It does not draw one at random.
- **`repetition_penalty=1.0`.** This leaves scores for repeated tokens alone.
  A higher penalty can change which token wins even with greedy decoding.
- **Stop at `"\nQ:"`.** A new line starting with `Q:` can mean the model has
  begun another question. The answer reader also cuts the text there.
- **First “answer is” followed by a number.** A model may give an answer, explain it and
  change its mind. Taking the first match keeps the standard answer from
  getting credit for a later correction.
- **Nested samples.** Seed `42` gives the same shuffle for the same input list.
  The first 20 questions are also the first 20 of a run of 300.
- **Save after each batch.** On restart, the runner reads the IDs already
  on disk. It only asks the questions still missing from that prompt's file.

## How to run it

For OpenRouter, see the [command and cost](README.md#openrouter-from-the-command-line).
For Colab, set up the `colab` command and run this from the project folder.

```sh
./run_on_colab.sh gsm8k Qwen/Qwen2.5-0.5B-Instruct 20
```

Results are saved in `results/`. Run the same command again to continue a
stopped run. If Colab itself removes the machine, results not yet downloaded are lost.

On a machine with a CUDA GPU, you can also run the Python files directly.

```sh
python -m pip install -r requirements.txt
python run_experiment.py --dataset gsm8k --prompts math_standard math_cot --model Qwen/Qwen2.5-0.5B-Instruct --limit 20
python score.py
```

Repeat the command with the saved files in place to resume.
The defaults are 300 questions and 16 per batch. Use `--batch-size` to change the batch size.
Run `uvx pytest -q tests` for the CPU tests.

## How to add a dataset or prompt

**Dataset.** Write a loader in `load_data.py` that returns the same three fields.
Give each question a stable ID. Add the loader to `LOADERS` and its name to
the `--dataset` choices in `read_arguments` in both runners. Use that name when you run it.

**Prompt.** Copy a prompt to a new name in `prompts/`. Keep `{question}`
and show answers in the form “The answer is” followed by a number.
Use the new name without `.txt` after `--prompts`. For the Colab script,
add it to `PROMPTS` in `run_on_colab.sh`. A new name keeps old results separate.
