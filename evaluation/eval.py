import pandas as pd
import json
import os
# from datasets import Dataset
from openai import AsyncOpenAI 

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy ,AnswerCorrectness ,ContextRecall ,ContextPrecision

from app import build_rag

CSV_PATH ="data/evaluation/QA_dataset.csv"
RECORDS_PATH="data/evaluation/v3_3_luna_records.json"
USE_SAVED_RECORDS=False
EVALUATOR_LLM = "gpt-4o-mini"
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
            result = await score_one_record(record, metrics)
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

def load_evaluation_records():

    if not os.path.exists(RECORDS_PATH):
        raise FileNotFoundError(
            f"Saved evaluation records not found:{RECORDS_PATH}\n"
            f"Run with USE_SAVE_RECORDS=False first" 
        )

    with open(
        RECORDS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        evaluation_records =json.load(file)

    print(
        f"Loaded {len(evaluation_records)}"
        f"saved evaluation records"
    )

    return evaluation_records


def run_evaluation():
    #-------------------------------------------------
    #1. Load evaluation dataset
    #-------------------------------------------------
    if USE_SAVED_RECORDS:

        evaluation_records=load_evaluation_records()

    else:


        df = pd.read_csv(CSV_PATH)

        required_columns = {
            "question",
            "ground_truth"
        }

        missing_columns = required_columns -set(df.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns:{missing_columns}"
            )

        print(f"Loaded {len(df)} evaluation question")

        # --------------------------------------------------
        # 2. Build the existing V1 RAG system
        # --------------------------------------------------
        rag_chain ,retriever =build_rag()

        # --------------------------------------------------
        # 3. Run every evaluation question
        # --------------------------------------------------
        # questions =[]
        # answers=[]
        # contexts=[]
        # ground_truths=[]

        evaluation_records=[]

        

        for i , row in df.iterrows():

            question = row["question"]
            ground_truth = row["ground_truth"]

            print(
                f"\nGenerating RAG results {i+1}/{len(df)}"
            )
            print(f"Question: {question}")

            #retrieve documents
            retrieved_docs =retriever.invoke(question)

            #convert docs to strings
            retrieved_contexts =[
                doc.page_content
                for doc in retrieved_docs 
            ]

            #generate answer using v1 RAG chain
            answer = rag_chain.invoke({
                "question": question,
                "context" : retrieved_docs
            })

            print(f"Answer: {answer}")
            print(f"Retrieved contexts: {len(retrieved_contexts)}")



            #store evaluation data
            # questions.append(question)
            # answers.append(answer)
            # contexts.append(retrieved_contexts)
            # ground_truths.append(ground_truth)

            evaluation_records.append(
                {
                    "user_input":question,
                    "response":answer,
                    "retrieved_contexts":retrieved_contexts,
                    "reference":ground_truth  

                }
            )

        with open(RECORDS_PATH ,"w",encoding="utf-8") as file:
            json.dump(
                evaluation_records,
                file,
                indent=2,
                ensure_ascii=False,
            )
        print(
            f"\nEvaluation records saved to: {RECORDS_PATH}"
        )

    # --------------------------------------------------
    # 4. Create Ragas evaluation dataset
    # --------------------------------------------------
    # evaluation_data ={
    #     "user_input": questions,
    #     "response": answers,
    #     "retrieved_contexts":contexts,
    #     "reference":ground_truths
    # }


    # print("\nEvaluation data lengths:")
    print("\nEvaluation records ready")

    print(
        f"Evaluation records: "
        f"{len(evaluation_records)}"
    )

    # print(
    #     f"user_input: {len(evaluation_data['user_input'])}"
    # )

    # print(
    #     f"response: {len(evaluation_data['response'])}"
    # )

    # print(
    #     f"retrieved_contexts: {len(evaluation_data['retrieved_contexts'])}"
    # )

    # print(
    #     f"reference: {len(evaluation_data['reference'])}"
    # )
    # dataset =Dataset.from_dict(evaluation_data)

    print("\nEvaluation dataset created")

    print(
        f"Evaluation records:{len(evaluation_records)}"
    )


    # --------------------------------------------------
    # 5. Run Ragas metrics
    # --------------------------------------------------
    print("\nCreating Ragas evaluator LLM...")

    openai_client =AsyncOpenAI()
    evaluator_llm =llm_factory(
        EVALUATOR_LLM,
        client=openai_client,
        max_tokens=4096,
    )


    print("Creating Ragas evaluator embeddings...")
    embedding_client=AsyncOpenAI()
    evaluator_embeddings= embedding_factory(
        "openai",
        model=EVALUATOR_EMBEDDING_MODEL,
        client= embedding_client,
        interface="modern",
    )


    metrics =[
        Faithfulness(
            llm=evaluator_llm
        ),
        AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
        AnswerCorrectness(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
        ContextPrecision(
            llm=evaluator_llm,
        ),
        ContextRecall(
            llm=evaluator_llm,
        ),
    ]

    
    
    print("\nRunning RAGAS evaluation...")

    results = asyncio.run(
    evaluate_records(
        evaluation_records,
        metrics,
    )
)


    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n")
    print("=" * 70)
    print("V3.3 Luna (RRF fix + gpt-5.6-luna) BASELINE EVALUATION")
    print("=" * 70)

    results_df = pd.DataFrame(results)

    print(results_df)


    # --------------------------------------------------
    # Display average scores
    # --------------------------------------------------
    print("V3.3 Luna (RRF fix + gpt-5.6-luna) BASELINE EVALUATION")

    print("\nAverage Scores:")

    print(
        f"Faithfulness: "
        f"{results_df['faithfulness'].mean():.4f}"
    )

    print(
        f"Answer Relevancy: "
        f"{results_df['answer_relevancy'].mean():.4f}"
    )

    print(
        f"Answer Correctness: "
        f"{results_df['answer_correctness'].mean():.4f}"
    )

    print(
        f"Context Precision: "
        f"{results_df['context_precision'].mean():.4f}"
    )

    print(
        f"Context Recall: "
        f"{results_df['context_recall'].mean():.4f}"
    )

    results_df.to_csv(
        "data/evaluation/v3_3_luna_results.csv",
        index=False,
    )

    print(
        "\nResults saved to "
        "data/evaluation/v3_3_luna_results.csv"
    )

    return results_df

if __name__=="__main__":
    run_evaluation()