import os 
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL ="text-embedding-3-small"

CHAT_MODEL='gpt-6-luna'


CHUNK_SIZE= 1000
CHUNK_OVERLAP=200

TOP_K =4

RETRIEVAL_K =10

MMR_LAMBDA =0.7

BM25_K=10

VECTOR_WEIGHT=0.5
BM25_WEIGHT=0.5

RRF_K=60

RERANKER_MODEL= "ms-marco-MiniLM-L-12-v2"

# Saved FAISS index for the default PDF (rebuilt only when the PDF or settings change)
INDEX_DIR = "data/indexes/default"

# OpenAI calls: seconds before giving up, and automatic retries
# (the client backs off between retries on timeouts and rate limits)
OPENAI_TIMEOUT = 60
OPENAI_MAX_RETRIES = 3

# Server-side usage limits for the Streamlit demo. These live in server memory,
# so refreshing the page does not reset them (a server restart does).
QUESTIONS_PER_IP_PER_DAY = 10
QUESTIONS_PER_DAY_TOTAL = 200

# Chat memory
MEMORY_TURNS = 4                 # previous question/answer pairs sent to the model
MAX_HISTORY_CHARS_PER_MSG = 600  # long answers are trimmed to keep cost down

# Cost tracking. Prices are USD per 1M tokens, checked against OpenAI's
# pricing (developers.openai.com/api/docs/pricing) on 2026-12-13.
CHAT_PRICES = {
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
}
EMBEDDING_PRICES = {
    "text-embedding-3-small": 0.02,
}

# Developer-only: set SHOW_COST=1 in .env to show cost in the Streamlit app.
SHOW_COST = os.getenv("SHOW_COST", "0") == "1"  
