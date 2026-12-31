"""Runs on the Colab machine: unpack the project, then run the experiment."""

import os
import subprocess
import sys

PROJECT = "/content/cot-project"


def run(command):
    process = subprocess.Popen(
        command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait() != 0:
        sys.exit(f"Failed: {' '.join(command)}")


os.makedirs(PROJECT, exist_ok=True)
run(["tar", "-xzf", "/content/project.tgz"])

run([
    sys.executable, "run_experiment.py",
    "--dataset", os.environ["DATASET"],
    "--model", os.environ["MODEL"],
    "--limit", os.environ["LIMIT"],
    "--prompts", *os.environ["PROMPTS"].split(),
])

run([sys.executable, "score.py"])
