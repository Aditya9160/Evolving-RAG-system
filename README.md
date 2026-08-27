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
* GPT-4o-mini for answer generation
* RAGAS for evaluation

## Pipeline

```text
PDF
 ↓
Document Loading & Chunking
 ↓
Vector Search + BM25
 ↓
Hybrid Retrieval
 ↓
FlashRank Reranking
 ↓
GPT-4o-mini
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

## Tech Stack

Python · LangChain · FAISS · BM25 · FlashRank · OpenAI · RAGAS

## Project Goal

The goal is to understand **how different RAG components affect retrieval and answer quality**, rather than simply adding techniques without evaluation.

This project serves as a practical learning project for building and evaluating RAG systems.

## Author

**Aditya**
