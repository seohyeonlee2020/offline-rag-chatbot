import subprocess
import argparse
import sys
from pathlib import Path
from itertools import product
from datetime import datetime
import csv

from chatbot_engine import ANSWERING_MODEL_CHOICE
from eval_run import EVAL_MODES

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
EVAL_SCRIPT = PROJECT_DIR / "eval_run.py"


# pass off judge model as a parameter
parser = argparse.ArgumentParser()
parser.add_argument(
    "--judge-model",
    default="gpt-oss:120b-cloud",
    help="higher-parameter model used to judge answers",
)

parser.add_argument(
    "--start-from",
    choices=ANSWERING_MODEL_CHOICE,
    default=ANSWERING_MODEL_CHOICE[0],
    help="Answering model to start the experiment sequence from",
)

args = parser.parse_args()

JUDGE_MODEL = args.judge_model

# Unique folder for each batch execution
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = PROJECT_DIR / "experiment_runs" / TIMESTAMP

LOG_DIR = RUN_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# EXPERIMENT EXECUTION
# --------------------------------------------------

start_index = ANSWERING_MODEL_CHOICE.index(args.start_from)
selected_models = ANSWERING_MODEL_CHOICE[start_index:]

experiments = list(product(selected_models, EVAL_MODES))

print(f"Total experiments: {len(experiments)}")

summary = []

for index, (answering_model, eval_mode) in enumerate(experiments, start=1):
    run_name = f"{answering_model}_{eval_mode}"
    safe_name = run_name.replace("+", "plus").replace(":", "_")

    print("\n" + "=" * 60)
    print(f"Experiment {index}/{len(experiments)}")
    print(f"Answering model: {answering_model}")
    print(f"Evaluation mode: {eval_mode}")
    print("=" * 60)

    command = [
        sys.executable,
        str(EVAL_SCRIPT),
        "--answering-model",
        answering_model,
        "--judge-model",
        JUDGE_MODEL,
        "--eval-mode",
        eval_mode,
    ]

    log_path = LOG_DIR / f"{safe_name}.log"

    start_time = datetime.now()

    try:
        with open(log_path, "w", encoding="utf-8") as log_file:
            result = subprocess.run(
                command,
                cwd=PROJECT_DIR,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )

        status = "success" if result.returncode == 0 else "failed"

        error = ""

    except Exception as exc:
        status = "failed"
        error = str(exc)
        result = None

    elapsed = (datetime.now() - start_time).total_seconds()

    summary.append(
        {
            "answering_model": answering_model,
            "eval_mode": eval_mode,
            "status": status,
            "exit_code": result.returncode if result else None,
            "duration_seconds": elapsed,
            "log_file": str(log_path),
            "error": error,
        }
    )

    print(f"Status: {status}")
    print(f"Duration: {elapsed:.1f} seconds")

# --------------------------------------------------
# SAVE MASTER SUMMARY
# --------------------------------------------------

summary_path = RUN_DIR / "experiment_summary.csv"

with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())

    writer.writeheader()
    writer.writerows(summary)

print("\n" + "=" * 60)
print("BATCH COMPLETE")
print(f"Experiments: {len(experiments)}")
print(f"Successful: {sum(r['status'] == 'success' for r in summary)}")
print(f"Failed: {sum(r['status'] == 'failed' for r in summary)}")
print(f"Summary: {summary_path}")
print("=" * 60)
