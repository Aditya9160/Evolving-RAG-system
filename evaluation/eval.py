import pandas as pd
import json
import os
# from datasets import Dataset
from openai import AsyncOpenAI 

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy ,AnswerCorrectness ,ContextRecall ,ContextPrecision

from app import build_rag
from config import EVAL_PDF_PATH, EVAL_INDEX_DIR
from utils.logging_setup import setup_logging
from utils.cost import Usage, message_text, usage_from_message, format_usage

CSV_PATH ="data/evaluation/QA_dataset.csv"

# --- Experiment settings: change these for every run ---
VERSION_NAME = "v4.0.1 baseline recheck after chat memory (gpt-6-luna answers + gpt-6-luna judge)"
RECORDS_PATH = "data/evaluation/v4_0_1_recheck_records.json"      # answers (generated or loaded)
RESULTS_PATH = "data/evaluation/v4_0_1_recheck_results.csv"  # scores written here
USE_SAVED_RECORDS = False  # True = re-score saved answers, False = generate new answers

# The answer prompt tells the model to say this when the documents don't contain the answer
REFUSAL_PHRASE = "don't know"
METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
]

EVALUATOR_LLM = "gpt-6-luna"
EVALUATOR_EMBEDDING_MODEL = "text-embedding-3-small"
EVAL_CONCURRENCY = 8  # records scored in parallel; lower it if you hit rate limits

import asyncio


async def evaluate_records(evaluation_records, metrics):
    # Score several records at the same time instead of one by one.
    # The semaphore caps how many run at once to avoid OpenAI rate limits.
    semaphore = asyncio.Semaphore(EVAL_CONCURRENCY)
    total = len(evaluation_records)
    done = 0

    async def score_record(record):
        nonlocal done
        async with semaphore:
            try:
                result = await score_one_record(record, metrics)
            except Exception as error:
                # One failed question (e.g. a timeout) must not crash the whole run.
                # Its scores become empty (NaN) and are left out of the averages.
                print(f"FAILED to score: {record['user_input'][:60]} -> {error!r}", flush=True)
                result = {"question": record["user_input"], "error": repr(error)}
                for metric in METRIC_COLUMNS:
                    result[metric] = float("nan")
        done += 1
        print(f"Scored {done}/{total}", flush=True)
        return result

    # gather keeps results in the same order as evaluation_records
    return list(await asyncio.gather(
        *(score_record(record) for record in evaluation_records)
    ))


async def score_one_record(record, metrics):

    

    # ----------------------------------------------
    # Faithfulness
    # ----------------------------------------------

    faithfulness_task = metrics[0].ascore(
        user_input=record["user_input"],
        response=record["response"],
        retrieved_contexts=record["retrieved_contexts"],
    )


    # ----------------------------------------------
    # Answer Relevancy
    # ----------------------------------------------

    relevancy_task = metrics[1].ascore(
        user_input=record["user_input"],
        response=record["response"],
    )



    # ----------------------------------------------
    # Answer Correctness
    # ----------------------------------------------

    correctness_task =  metrics[2].ascore(
        user_input=record["user_input"],
        response=record["response"],
        reference=record["reference"],
    )



    context_precision_task =  metrics[3].ascore(
        user_input=record["user_input"],
        reference=record["reference"],
        retrieved_contexts=record["retrieved_contexts"],
    )
    


    context_recall_task =  metrics[4].ascore(
        user_input=record["user_input"],
        reference=record["reference"],
        retrieved_contexts=record["retrieved_contexts"],
    )
    
    (
        faithfulness_result,
        relevancy_result,
        correctness_result,
        context_precision_result,
        context_recall_result,
    ) = await asyncio.gather(
        faithfulness_task,
        relevancy_task,
        correctness_task,
        context_precision_task,
        context_recall_task,
    )


    row_result = {
        "question": record["user_input"],
        "answer": record["response"],
        "reference": record["reference"],

        "faithfulness":faithfulness_result.value,
        "answer_relevancy":relevancy_result.value,
        "answer_correctness":correctness_result.value,
        "context_precision":context_precision_result.value,
        "context_recall":context_recall_result.value,
    }

    return row_result

def load_dataset():
    """
    Load the QA dataset. Older datasets without the metadata
    columns are treated as answerable text questions.
    """
    df = pd.read_csv(CSV_PATH)

    missing_columns = {"question", "ground_truth"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns:{missing_columns}")

    defaults = {"category": "uncategorized", "answerable": "yes", "source_type": "text"}
    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default
        df[column] = df[column].fillna(default).astype(str).str.strip().str.lower()

    print(f"Loaded {len(df)} evaluation questions")
    return df


def load_evaluation_records():

    if not os.path.exists(RECORDS_PATH):
        raise FileNotFoundError(
            f"Saved evaluation records not found:{RECORDS_PATH}\n"
            f"Run with USE_SAVED_RECORDS=False first"
        )

    with open(RECORDS_PATH, "r", encoding="utf-8") as file:
        evaluation_records = json.load(file)

    print(f"Loaded {len(evaluation_records)} saved evaluation records")
    return evaluation_records


def generate_records(df):
    """
    Run every dataset question through the RAG system and save the answers.
    """
    rag_chain, retriever = build_rag(EVAL_PDF_PATH, EVAL_INDEX_DIR)
    evaluation_records = []
    total_usage = Usage()

    for i, row in df.iterrows():
        question = row["question"]
        print(f"\nGenerating RAG results {i+1}/{len(df)}", flush=True)
        print(f"Question: {question}")

        retrieved_docs = retriever.invoke(question)
        message = rag_chain.invoke({"question": question, "context": retrieved_docs})
        answer = message_text(message)
        usage = usage_from_message(message)
        total_usage += usage

        print(f"Answer: {answer}")

        evaluation_records.append({
            "user_input": question,
            "response": answer,
            "retrieved_contexts": [doc.page_content for doc in retrieved_docs],
            "reference": row["ground_truth"],
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": usage.cost,
        })

    with open(RECORDS_PATH, "w", encoding="utf-8") as file:
        json.dump(evaluation_records, file, indent=2, ensure_ascii=False)

    print(f"\nEvaluation records saved to: {RECORDS_PATH}")
    print(
        f"Answer generation cost: {format_usage(total_usage)}, "
        f"avg ${total_usage.cost / len(df):.5f}/question"
    )
    return evaluation_records


def attach_metadata(evaluation_records, df):
    """
    Copy category / answerable / source_type from the dataset onto each record.
    Records and dataset rows must be in the same order.
    """
    if len(evaluation_records) != len(df):
        raise ValueError(
            f"{len(evaluation_records)} records but {len(df)} dataset rows"
        )

    for record, (_, row) in zip(evaluation_records, df.iterrows()):
        if record["user_input"] != row["question"]:
            raise ValueError(
                f"Record and dataset question do not match:\n"
                f"{record['user_input']}\n{row['question']}"
            )
        record["category"] = row["category"]
        record["answerable"] = row["answerable"]
        record["source_type"] = row["source_type"]

    return evaluation_records


def is_refusal(response):
    # Normalise curly apostrophes so "don’t know" also matches
    return REFUSAL_PHRASE in response.replace("’", "'").lower()


def create_metrics():
    print("\nCreating Ragas evaluator LLM...")
    evaluator_llm = llm_factory(
        EVALUATOR_LLM,
        client=AsyncOpenAI(timeout=180, max_retries=5),
        max_tokens=4096,
    )

    # Reasoning models (gpt-5.x, gpt-6, o-series) only accept the default
    # temperature, no top_p, and need max_completion_tokens instead of max_tokens.
    # RAGAS doesn't recognise names like "gpt-5.6-luna", so fix the args here.
    if EVALUATOR_LLM.startswith(("gpt-5", "gpt-6", "o")):
        args = evaluator_llm.model_args
        args["max_completion_tokens"] = args.pop("max_tokens", 4096)
        args.pop("temperature", None)
        args.pop("top_p", None)

    print("Creating Ragas evaluator embeddings...")
    evaluator_embeddings = embedding_factory(
        "openai",
        model=EVALUATOR_EMBEDDING_MODEL,
        client=AsyncOpenAI(timeout=180, max_retries=5),
        interface="modern",
    )

    return [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        AnswerCorrectness(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm),
    ]


def print_report(results_df):
    scored = results_df[results_df["evaluation_type"] == "ragas"]
    refusal = results_df[results_df["evaluation_type"] == "refusal"]
    excluded = results_df[results_df["evaluation_type"] == "excluded"]

    print("\n" + "=" * 70)
    print(VERSION_NAME)
    print("=" * 70)

    failed = int(scored[METRIC_COLUMNS].isna().all(axis=1).sum())
    if failed:
        print(f"\nWARNING: {failed} question(s) failed to score and are left out of the averages")

    print(f"\nRAGAS scores ({len(scored)} answerable text questions):")
    for metric in METRIC_COLUMNS:
        print(f"  {metric:<20} {scored[metric].mean():.4f}")

    print("\nScores per category:")
    print(scored.groupby("category")[METRIC_COLUMNS].mean().round(3).to_string())

    if len(refusal):
        correct = int(refusal["refusal_correct"].sum())
        print(
            f"\nRefusal accuracy (unanswerable questions): "
            f"{correct}/{len(refusal)} = {correct / len(refusal):.0%}"
        )

    # Answerable questions where the model wrongly said "I don't know"
    false_refusals = int((scored["refusal_correct"] == False).sum())
    print(f"False refusals on answerable questions: {false_refusals}/{len(scored)}")

    if len(excluded):
        print(
            f"\nExcluded (answer only in an image, system reads text only): "
            f"{len(excluded)} -> ids {excluded['id'].tolist()}"
        )


def run_evaluation():
    setup_logging()
    df = load_dataset()

    if USE_SAVED_RECORDS:
        evaluation_records = load_evaluation_records()
    else:
        evaluation_records = generate_records(df)

    evaluation_records = attach_metadata(evaluation_records, df)

    # Split records by how they should be evaluated:
    #   ragas    -> answerable questions with the answer in the text
    #   refusal  -> unanswerable questions: did the model say "I don't know"?
    #   excluded -> answer only exists in an image the system cannot read
    ragas_records = [
        r for r in evaluation_records
        if r["answerable"] == "yes" and r["source_type"] == "text"
    ]

    metrics = create_metrics()

    print(f"\nRunning RAGAS evaluation on {len(ragas_records)} questions...")
    ragas_results = asyncio.run(evaluate_records(ragas_records, metrics))
    ragas_by_question = {row["question"]: row for row in ragas_results}

    rows = []
    for i, record in enumerate(evaluation_records):
        row = {
            "id": df.iloc[i]["id"] if "id" in df.columns else i + 1,
            "question": record["user_input"],
            "answer": record["response"],
            "reference": record["reference"],
            "category": record["category"],
            "answerable": record["answerable"],
            "source_type": record["source_type"],
        }

        if record["answerable"] == "no":
            row["evaluation_type"] = "refusal"
            row["refusal_correct"] = is_refusal(record["response"])
        elif record["source_type"] != "text":
            row["evaluation_type"] = "excluded"
            row["refusal_correct"] = None
        else:
            row["evaluation_type"] = "ragas"
            # True = answered (correct behaviour), False = wrongly said "I don't know"
            row["refusal_correct"] = not is_refusal(record["response"])
            scores = ragas_by_question[record["user_input"]]
            for metric in METRIC_COLUMNS:
                row[metric] = scores[metric]

        rows.append(row)

    results_df = pd.DataFrame(rows)
    print_report(results_df)

    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to {RESULTS_PATH}")

    return results_df


if __name__ == "__main__":
    run_evaluation()
