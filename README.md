# Evolving RAG System

A learning-focused Retrieval-Augmented Generation (RAG) project built to systematically improve retrieval and answer quality through controlled experiments.

## Overview

This project explores how different RAG techniques affect the quality of answers generated from a PDF knowledge base.

The system uses:

* PDF document loading and chunking
* OpenAI embeddings
* FAISS vector search
* MMR retrieval
* BM25 hybrid search
* FlashRank reranking
* GPT-6-luna for answer generation
* RAGAS for evaluation

## Pipeline

```text
PDF
 ↓
Document Loading & Chunking
 ↓
Vector Search (MMR) + BM25
 ↓
Hybrid Retrieval (Reciprocal Rank Fusion)
 ↓
FlashRank Reranking (top 4)
 ↓
GPT-6-luna
 ↓
Answer
 ↓
RAGAS Evaluation
```

## Latest Evaluation Results

**Version v4.0.1** (December 2026): `gpt-6-luna` answers each question and the RAGAS judge scores it. The test set has 40 questions: 34 answerable text questions are scored, 4 questions the document can't answer test whether the system says "I don't know", and 2 image-only questions are skipped because the system reads text only.

| Metric | Score | What it means |
|---|---|---|
| Faithfulness | **0.93** | The answer sticks to the retrieved text (no made-up facts) |
| Answer Relevancy | **0.72** | The answer addresses the question that was asked |
| Answer Correctness | **0.72** | The answer matches the reference answer |
| Context Precision | **0.92** | The retrieved passages are on-topic |
| Context Recall | **0.88** | The retrieved passages contain the facts needed |
| Refusal accuracy | **4 / 4** | Says "I don't know" when the document has no answer |
| False refusals | **2 / 34** | Answerable questions it wrongly refused |

Scores range from 0 to 1 (higher is better). The judge model has some randomness, so differences of about ±0.02 between runs are noise.

<details>
<summary>Scores per question type</summary>

| Category | Faithfulness | Relevancy | Correctness | Ctx Precision | Ctx Recall |
|---|---|---|---|---|---|
| Compare | 0.95 | 0.70 | 0.72 | 0.97 | 0.92 |
| Explain | 0.89 | 0.65 | 0.76 | 0.98 | 0.94 |
| Fact | 0.88 | 0.79 | 0.77 | 0.98 | 1.00 |
| List | 0.96 | 0.70 | 0.64 | 0.71 | 0.78 |
| Paraphrase | 1.00 | 0.77 | 0.71 | 1.00 | 0.73 |

</details>

**Known weak spot:** questions that ask for a list. When a list is split across chunks, only part of it is retrieved, so the system either gives a partial list or refuses (the 2 false refusals are both list questions). Retrieving more passages (Top-K 4 → 6) is the next planned experiment.

Full per-question results: [`data/evaluation/v4_0_1_recheck_results.csv`](data/evaluation/v4_0_1_recheck_results.csv)

## Experiments

The project was improved incrementally by changing one component at a time, including:

* Top-K retrieval
* MMR retrieval and lambda tuning
* Chunk size and overlap
* FlashRank reranking
* Generation prompt
* Hybrid BM25 + vector retrieval

Each experiment was evaluated using RAGAS metrics such as:

* Faithfulness
* Answer Relevancy
* Answer Correctness
* Context Precision
* Context Recall

## Project Structure

```text
app.py               # Builds the RAG pipeline + command-line Q&A loop
streamlit_app.py     # Streamlit chat demo (5 questions/session, 10/day per IP, 15s cooldown)
config.py            # Models, chunking, retrieval and fusion settings
ingestion/           # PDF loading, chunking, FAISS indexing (saved to data/indexes/)
retrieval/           # Hybrid retriever (MMR + BM25 + RRF) and FlashRank reranker
generation/          # Prompt and answer-generation chain
evaluation/eval.py   # RAGAS evaluation over data/evaluation/QA_dataset.csv
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```text
OPENAI_API_KEY=your-key-here
```

Place the source PDF at `data/documents/blackbook.pdf`.

## Usage

```bash
python app.py                    # command-line Q&A
streamlit run streamlit_app.py   # web demo
python -m evaluation.eval        # run RAGAS evaluation
```

Evaluation notes:

* Experiment settings (`VERSION_NAME`, `RECORDS_PATH`, `RESULTS_PATH`) are at the top of `evaluation/eval.py`; give every experiment new file names so earlier results are not overwritten.
* Set `USE_SAVED_RECORDS = True` to re-score saved answers without regenerating them.
* `EVAL_CONCURRENCY` controls how many questions are scored in parallel (default 8); lower it if you hit OpenAI rate limits.
* The evaluator (judge) model is `gpt-6-luna`. Runs up to v3.3 were judged by `gpt-4o-mini` on all 40 questions, so compare new runs with the **v4.0.1 baseline** (re-check after chat memory), not with older versions.
* `QA_dataset.csv` has `category`, `answerable` and `source_type` columns. RAGAS scores only answerable text questions; unanswerable questions are checked for a correct "I don't know" (refusal accuracy); image-only questions are skipped.
* Results are reported overall, per category, plus refusal accuracy and false refusals. A question that fails to score (e.g. timeout) is left out of the averages instead of crashing the run.

## Recent Changes

* **Saved index:** the FAISS index is saved to `data/indexes/default/` and loaded on startup, so the PDF is no longer re-embedded on every restart. It is rebuilt only when the PDF, embedding model or chunk settings change.
* **Friendlier errors:** OpenAI calls have a 60 s timeout and 3 automatic retries; if they still fail, users see a short "please try again" message and the full error goes to the server log.
* **Usage limits that survive a refresh:** besides the 5-per-session cap, the Streamlit demo now limits each IP address to 10 questions a day and all users to 200 a day (`config.py`). Also set a monthly spend cap in the OpenAI dashboard.
* **Pinned dependencies:** `requirements.txt` lists exact versions.
* **Models:** answer model and evaluation judge are both `gpt-6-luna` (cheapest option). Reasoning models only accept default settings, so `generation/chain.py` and `evaluation/eval.py` skip temperature/top_p for them.
* **Fairer evaluation dataset:** questions are tagged by category; unanswerable and image-only questions are no longer averaged into the RAGAS scores.
* **Hybrid retrieval fix:** Reciprocal Rank Fusion now matches documents by their text instead of their in-memory object identity. Previously a chunk found by both vector search and BM25 was treated as two different documents, so it never received the combined score.
* **Streamlit cooldown fix:** the time of the last question is now actually recorded, so the 15-second cooldown between questions works.
* **Faster evaluation:** RAGAS scoring now runs several questions in parallel instead of one at a time, with live `Scored N/total` progress.

## Tech Stack

Python · LangChain · FAISS · BM25 · FlashRank · OpenAI · RAGAS

## Project Goal

The goal is to understand **how different RAG components affect retrieval and answer quality**, rather than simply adding techniques without evaluation.

This project serves as a practical learning project for building and evaluating RAG systems.

## Author

**Aditya**
