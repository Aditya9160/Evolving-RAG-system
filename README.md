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
* GPT-5.6-luna for answer generation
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
GPT-5.6-luna
 ↓
Answer
 ↓
RAGAS Evaluation
```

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
streamlit_app.py     # Streamlit chat demo (5 questions/session, 15s cooldown)
config.py            # Models, chunking, retrieval and fusion settings
ingestion/           # PDF loading, chunking, FAISS indexing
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

* Set `RECORDS_PATH` in `evaluation/eval.py` to a new file name for each experiment so earlier results are not overwritten.
* Set `USE_SAVED_RECORDS = True` to re-score saved answers without regenerating them.
* `EVAL_CONCURRENCY` controls how many questions are scored in parallel (default 8); lower it if you hit OpenAI rate limits.
* The evaluator (judge) model is kept at `gpt-4o-mini` so scores stay comparable across experiments.

## Recent Changes

* **Answer model:** switched from GPT-4o-mini to GPT-5.6-luna.
* **Hybrid retrieval fix:** Reciprocal Rank Fusion now matches documents by their text instead of their in-memory object identity. Previously a chunk found by both vector search and BM25 was treated as two different documents, so it never received the combined score.
* **Streamlit cooldown fix:** the time of the last question is now actually recorded, so the 15-second cooldown between questions works.
* **Faster evaluation:** RAGAS scoring now runs several questions in parallel instead of one at a time, with live `Scored N/total` progress.
* **`.gitignore` fix:** `.vscode/` and `blackbook.pdf` are now ignored correctly.

## Tech Stack

Python · LangChain · FAISS · BM25 · FlashRank · OpenAI · RAGAS

## Project Goal

The goal is to understand **how different RAG components affect retrieval and answer quality**, rather than simply adding techniques without evaluation.

This project serves as a practical learning project for building and evaluating RAG systems.

## Author

**Aditya**
