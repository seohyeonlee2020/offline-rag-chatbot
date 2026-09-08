from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from chatbot_engine import ChatbotEngine
from chatbot_engine import *

EVAL_DATASET_PATH = "./eval_dataset/test_matrix.csv"


engine = ChatbotEngine()


# find free, appropriate judge LLM
llm = llm


# pull up evaluation matrix
eval_dataset = pd.read_csv()

# Generate answers and collect contexts
print("[EVAL] Generating answers for evaluation dataset...")
eval_data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
for q, gt in zip(eval_questions, ground_truths):
    answer = engine.query(q)
    eval_data["question"].append(q)
    eval_data["answer"].append(answer)
    eval_data["contexts"].append([d.page_content for d in docs])
    eval_data["ground_truth"].append(gt)
    print(f"  ✓ {q[:60]}...")

dataset = Dataset.from_dict(eval_data)
print(f"\n[EVAL] Running RAGAS (4 metrics × {len(eval_questions)} questions)...")

result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=llm,
    embeddings=embeddings,
)

df = result.to_pandas()
print(f"\n{'=' * 55}")
print("RAGAS EVALUATION RESULTS")
print(f"{'=' * 55}")
for i, row in df.iterrows():
    print(f"\nQ{i + 1}: {eval_questions[i][:55]}...")
    print(f"  Faithfulness:      {row['faithfulness']:.3f}")
    print(f"  Answer Relevancy:  {row['answer_relevancy']:.3f}")
    print(f"  Context Precision: {row['context_precision']:.3f}")
    print(f"  Context Recall:    {row['context_recall']:.3f}")

print(f"\n{'─' * 55}")
print("AGGREGATE SCORES")
print(f"{'─' * 55}")
for metric in [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]:
    vals = df[metric].dropna()
    print(f"  {metric:<25} {vals.mean():.3f}")
