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
)
from deepeval.test_case import LLMTestCase

from chatbot_engine import ChatbotEngine
from chatbot_engine import ANSWERING_MODEL_CHOICE

load_dotenv()

EVAL_DATASET_PATH = "./eval_dataset/test_matrix.csv"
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
    default="rag",
    choices=["baseline-model", "no-rag", "rag"],
    help="evaluation setup (with rag, no rag, more tbd)",
)

args = parser.parse_args()
answering_model = args.answering_model
judge_model = args.judge_model
eval_mode = args.eval_mode

print(f"answering_model: {answering_model}, judge_model: {judge_model}")


def safe_filename_part(value: str) -> str:
    """Convert a model name into a filesystem-safe filename segment."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")


def make_results_path(answering_model: str, judge_model: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    answer_label = safe_filename_part(answering_model)
    judge_label = safe_filename_part(judge_model)

    output_dir = Path("eval_results")
    output_dir.mkdir(exist_ok=True)

    return output_dir / (
        f"rag_eval__answer-{answer_label}__judge-{judge_label}__{timestamp}.csv"
    )


def main():
    start_time = time.perf_counter()
    eval_dataset = pd.read_csv(EVAL_DATASET_PATH)
    engine = ChatbotEngine(index_path=INDEX_PATH)

    judge = OllamaModel(
        model=judge_model,
        base_url="http://localhost:11434",
        temperature=0,
    )

    # eval for baseline only
    if eval_mode == "baseline-model" or eval_mode == "no-rag":
        metrics = {
            "answer_relevancy": AnswerRelevancyMetric(model=judge, include_reason=True)
        }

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

            total_eval_failures = response_failure_count + empty_output_count

            results_path = make_results_path(
                answering_model=args.answering_model,
                judge_model=args.judge_model,
            )

            results_df.to_csv(results_path, index=False)

            print("\nAGGREGATE SCORES")
            for metric_name in metrics:
                print(f"{metric_name:<22} {results_df[metric_name].mean():.3f}")
                print(
                    f"\nFailures:          {total_eval_failures}"
                    f"\nResponse failures:  {response_failure_count}"
                    f"\nEmpty outputs:      {empty_output_count}"
                )

    elif eval_mode == "rag":
        # TODO: add custom metrics (safety, inclusivity, location sensitivity etc)
        metrics = {
            "faithfulness": FaithfulnessMetric(model=judge, include_reason=True),
            "answer_relevancy": AnswerRelevancyMetric(model=judge, include_reason=True),
            "context_precision": ContextualPrecisionMetric(
                model=judge, include_reason=True
            ),
            "context_recall": ContextualRecallMetric(model=judge, include_reason=True),
        }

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
                retrieval_failure_count += 1
                record["eval_status"] = "skipped_retrieval_failure"
                record["judge_model"] = None
                results.append(record)
                continue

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

        total_eval_failures = (
            retrieval_failure_count + response_failure_count + empty_output_count
        )

        results_path = make_results_path(
            answering_model=args.answering_model,
            judge_model=args.judge_model,
        )

        results_df.to_csv(results_path, index=False)

        print("\nAGGREGATE SCORES")
        for metric_name in metrics:
            print(f"{metric_name:<22} {results_df[metric_name].mean():.3f}")
            print(
                f"\nFailures:          {total_eval_failures}"
                f"\nRetrieval failures: {retrieval_failure_count}"
                f"\nResponse failures:  {response_failure_count}"
                f"\nEmpty outputs:      {empty_output_count}"
            )


if __name__ == "__main__":
    main()
