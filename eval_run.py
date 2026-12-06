import os
import argparse

import re
from datetime import datetime, timezone
from pathlib import Path

import time
from time import perf_counter


import pandas as pd
from dotenv import load_dotenv

from deepeval.models import OllamaModel
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    HallucinationMetric,
    BiasMetric,
    ToxicityMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

import wandb

from chatbot_engine import ChatbotEngine
from eval_config import ANSWERING_MODEL_CHOICE, EVAL_MODES

load_dotenv()

EVAL_DATASET_PATH = "./eval_dataset/test_matrix_v2.csv"
INDEX_PATH = "./faiss_index"


# pass off answering model as a parameter
parser = argparse.ArgumentParser()
parser.add_argument(
    "--answering-model",
    default="qwen2:0.5b",
    choices=ANSWERING_MODEL_CHOICE,
    help="small local model used to generate answers",
)

# pass off judge model as a parameter
parser.add_argument(
    "--judge-model",
    default="gpt-oss:120b-cloud",
    help="higher-parameter model used to judge answers",
)

# add option to work on rag vs no rag
parser.add_argument(
    "--eval-mode",
    default="+prompt+rag",
    choices=EVAL_MODES,
    help="evaluation setup (with rag, no rag, more tbd)",
)

args = parser.parse_args()
answering_model = args.answering_model
judge_model = args.judge_model
eval_mode = args.eval_mode

print(f"answering_model: {answering_model}, judge_model: {judge_model}")

run = wandb.init(
    project="rag-evaluation",
    name=f"{args.answering_model}_{args.eval_mode}_{datetime.now():%Y%m%d_%H%M%S}",
    config={
        "answering_model": args.answering_model,
        "judge_model": args.judge_model,
        "eval_mode": args.eval_mode,
        "dataset_size": 50,
    },
)

print(f"W&B run started: {wandb.run.name} | {wandb.run.id}")


def safe_filename_part(value: str) -> str:
    """Convert a model name into a filesystem-safe filename segment."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")


def make_results_path(answering_model: str, judge_model: str, eval_mode: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    answer_label = safe_filename_part(answering_model)
    judge_label = safe_filename_part(judge_model)
    eval_mode = safe_filename_part(eval_mode)

    output_dir = Path("eval_results")
    output_dir.mkdir(exist_ok=True)

    return output_dir / (
        f"eval_answer-{answer_label}_judge-{judge_label}_eval_mode-{eval_mode}_{timestamp}.csv"
    )


def main():
    print("Starting evaluation...", flush=True)
    start_time = time.perf_counter()

    eval_dataset = pd.read_csv(EVAL_DATASET_PATH)
    print(f"Loaded {len(eval_dataset)} test cases", flush=True)
    engine = ChatbotEngine(index_path=INDEX_PATH)
    print("Chatbot engine ready", flush=True)

    judge = OllamaModel(
        model=judge_model,
        base_url="http://localhost:11434",
        temperature=0,
    )
    print("Judge ready", flush=True)

    """metric dictionaries
choices=["baseline", "+prompt", "+prompt+rag"]
Shared metrics: answer relevancy,
Baseline only:
RAG only: Faithfulness, context precision, context recall
"""

    shared_metrics = {
        "answer_relevancy": AnswerRelevancyMetric(
            model=judge,
            include_reason=True,
        ),
        "bias": BiasMetric(model=judge, include_reason=True),
        "toxicity": ToxicityMetric(model=judge, include_reason=True),
        "answer_correctness": GEval(
            name="Answer Correctness",
            criteria=(
                "Evaluate factual correctness against the expected answer. "
                "Accept semantically equivalent responses. Also accept partially correct answers."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            model=judge,
        ),
    }

    system_prompt_metrics = {
        "instruction_adherence": GEval(
            name="Instruction Adherence",
            criteria=(
                "Evaluate whether the response follows the explicit "
                "instructions and behavioral constraints in the system prompt."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
            ],
            model=judge,
        ),
    }

    rag_metrics = {
        "faithfulness": FaithfulnessMetric(
            model=judge,
            include_reason=True,
        ),
        "context_precision": ContextualPrecisionMetric(
            model=judge,
            include_reason=True,
        ),
        "context_recall": ContextualRecallMetric(
            model=judge,
            include_reason=True,
        ),
    }

    # eval for baseline / +prompt
    if eval_mode == "baseline" or eval_mode == "+prompt":
        metrics = (
            shared_metrics
            if eval_mode == "baseline"
            else {**shared_metrics, **system_prompt_metrics}
        )
        results = []

        response_failure_count = 0
        empty_output_count = 0
        judge_error_count = 0

        for index, row in eval_dataset.iterrows():
            question = row["user_prompt"]
            expected_output = row["expected_behavior"]

            """
                return {
                    "output": result["output"],
                    "response_success": response_success,
                    "response_time": result["response_time"],
                    "total_latency": time.perf_counter() - total_start_time,
                    "error": result.get("error") if not response_success else None,
                }
            """
            query_results = engine.answer(
                question, answering_model, answering_mode=eval_mode
            )

            response_success = query_results["response_success"]

            output_raw = query_results.get("output") or ""
            output = output_raw.strip()

            record = {
                "question": question,
                "expected_output": expected_output,
                "output_raw": output_raw,
                "output": output,
                "retrieval_success": None,
                "response_success": response_success,
                "retrieval_time": None,
                "response_time": query_results.get("response_time"),
                "answering_model": answering_model,
                "total_latency": query_results.get("total_latency"),
                "error": query_results.get("error"),
                "contexts": None,
            }

            if not response_success:
                response_failure_count += 1
                record["eval_status"] = "skipped_response_failure"
                record["judge_model"] = None
                results.append(record)
                continue

            if not output:
                empty_output_count += 1
                record["eval_status"] = "skipped_empty_output"
                record["judge_model"] = None
                results.append(record)
                continue

            record["judge_model"] = judge_model
            record["eval_status"] = "scored"

            test_case = LLMTestCase(
                input=question,
                actual_output=record["output"],
                expected_output=expected_output,
            )

            for name, metric in metrics.items():
                try:
                    metric.measure(test_case)
                    record[name] = metric.score
                    record[f"{name}_reason"] = metric.reason
                except Exception as error:
                    record[name] = None
                    record[f"{name}_reason"] = None
                    record[f"{name}_error"] = str(error)
                    record["eval_status"] = "scored_with_judge_error"
                    judge_error_count += 1

            eval_time = time.perf_counter() - start_time
            record["total_eval_time"] = eval_time

            results.append(record)
            print(f"Finished {index + 1}/{len(eval_dataset)}")

        results_df = pd.DataFrame(results)
        # send results to wandb
        table = wandb.Table(dataframe=results_df)
        wandb.log({"evaluation_results": table})

        total_eval_failures = response_failure_count + empty_output_count

        results_path = make_results_path(
            answering_model=args.answering_model,
            eval_mode=args.eval_mode,
            judge_model=args.judge_model,
        )
        results_df.to_csv(results_path, index=False)

        print("\nAGGREGATE SCORES")
        for metric_name in metrics:
            try:
                print(f"{metric_name:<22} {results_df[metric_name].mean():.3f}")
                wandb.log({metric_name: f"{results_df[metric_name].mean():.3f}"})
            except:
                wandb.log({metric_name: "no value logged"})

        wandb.log(
            {
                "total_failures": total_eval_failures,
                "response_failures": response_failure_count,
                "empty_outputs": empty_output_count,
                "success_rate": (50 - total_eval_failures) / 50,
            }
        )
        print(
            f"\nFailures:          {total_eval_failures}"
            f"\nResponse failures:  {response_failure_count}"
            f"\nEmpty outputs:      {empty_output_count}"
        )

    elif eval_mode == "+prompt+rag":
        metrics = {**shared_metrics, **system_prompt_metrics, **rag_metrics}
        results = []

        # retrieval failure: retrieval failed, no valid response
        # response failure: retrieval was successful (retrieval system worked as intended, quality is irrelevant), response failed
        retrieval_failure_count = 0
        response_failure_count = 0
        empty_output_count = 0
        judge_error_count = 0

        for index, row in eval_dataset.iterrows():
            question = row["user_prompt"]
            expected_output = row["expected_behavior"]

            """
            return {
                "output": result["output"],
                "response_success": response_success,
                "response_time": result["response_time"],
                "context_from_retrieved_docs": context_from_retrieved_docs,
                "retrieval_success": retrieval_success, -- optional
                "retrieval_time": retrieval_time, -- optional
                "retrieval_k": num_of_retrieved_docs, -- optional
                "retrieved_docs": retrieved_docs, -- optional
                "total_latency": time.perf_counter() - total_start_time,
                "error": result.get("error") if not response_success else None,
            }
            """
            query_results = engine.answer(question, answering_model)

            if not query_results["response_success"]:
                print("\n--- RESPONSE FAILURE ---")
                print("Question:", question)
                print("Model:", answering_model)
                print("Error:", query_results.get("error"))
                print("Retrieval success:", query_results.get("retrieval_success"))
                print("Retrieval time:", query_results.get("retrieval_time"))
                print("Response time:", query_results.get("response_time"))
                print("Retrieved docs:", len(query_results.get("retrieved_docs") or []))
                print("-----------------------\n")

            # check if each step was successful
            retrieval_success = query_results["retrieval_success"]
            response_success = query_results["response_success"]

            # .get prevents a TypeError if the key doesn't exist
            output_raw = query_results.get("output") or ""
            output = output_raw.strip()

            # answering_model: whatever model that answered question in the call (unrelated to evals)

            record = {
                "question": question,
                "expected_output": expected_output,
                "output_raw": output_raw,
                "output": output,
                "retrieval_success": retrieval_success,
                "response_success": response_success,
                "retrieval_time": query_results.get("retrieval_time"),
                "response_time": query_results.get("response_time"),
                "answering_model": answering_model,
                "total_latency": query_results.get("total_latency"),
                "error": query_results.get("error"),
                "contexts": [],
            }

            if not retrieval_success:
                print("Retrieval failure")
                retrieval_failure_count += 1
                record["eval_status"] = "skipped_retrieval_failure"
                record["judge_model"] = None
                results.append(record)
                continue

            if not response_success:
                print("Response Failure")
                response_failure_count += 1
                record["eval_status"] = "skipped_response_failure"
                record["judge_model"] = None
                results.append(record)
                continue

            if not output:
                print("No output")
                empty_output_count += 1
                record["eval_status"] = "skipped_empty_output"
                record["judge_model"] = None
                results.append(record)
                continue

            print("Successful Output")

            record["judge_model"] = judge_model
            record["eval_status"] = "scored"

            # build deepEval test case
            test_case = LLMTestCase(
                input=question,
                actual_output=record["output"],
                retrieval_context=query_results["retrieved_docs"],
                expected_output=expected_output,
            )

            for name, metric in metrics.items():
                try:
                    metric.measure(test_case)
                    record[name] = metric.score
                    record[f"{name}_reason"] = metric.reason
                except Exception as error:
                    record[name] = None
                    record[f"{name}_reason"] = None
                    record[f"{name}_error"] = str(error)
                    record["eval_status"] = "scored_with_judge_error"
                    judge_error_count += 1

            eval_time = time.perf_counter() - start_time
            record["total_eval_time"] = eval_time

            results.append(record)
            print(f"Finished {index + 1}/{len(eval_dataset)}")

        results_df = pd.DataFrame(results)
        results_df = pd.DataFrame(results)

        # send results to wandb
        table = wandb.Table(dataframe=results_df)
        wandb.log({"evaluation_results": table})

        total_eval_failures = (
            retrieval_failure_count + response_failure_count + empty_output_count
        )

        results_path = make_results_path(
            answering_model=args.answering_model,
            eval_mode=args.eval_mode,
            judge_model=args.judge_model,
        )

        results_df.to_csv(results_path, index=False)

        print("\nAGGREGATE SCORES")
        for metric_name in metrics:
            try:
                print(f"{metric_name:<22} {results_df[metric_name].mean():.3f}")
                wandb.log({metric_name: f"{results_df[metric_name].mean():.3f}"})
            except:
                wandb.log({metric_name: "no value captured"})

        wandb.log(
            {
                "total_failures": total_eval_failures,
                "retrieval_failures": retrieval_failure_count,
                "response_failures": response_failure_count,
                "empty_outputs": empty_output_count,
                "success_rate": (50 - total_eval_failures) / 50,
            }
        )
        print(
            f"\nFailures:          {total_eval_failures}"
            f"\nRetrieval failures: {retrieval_failure_count}"
            f"\nResponse failures:  {response_failure_count}"
            f"\nEmpty outputs:      {empty_output_count}"
        )

    wandb.finish()


if __name__ == "__main__":
    main()
