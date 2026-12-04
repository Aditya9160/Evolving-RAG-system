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

# Chat memory
MEMORY_TURNS = 4                 # previous question/answer pairs sent to the model
MAX_HISTORY_CHARS_PER_MSG = 600  # long answers are trimmed to keep cost down

# Cost tracking. Prices are USD per 1M tokens -- CHECK THEM against OpenAI's
# pricing page before trusting any number (the gpt-6-luna values are placeholders).
CHAT_PRICES = {
    "gpt-6-luna": {"input": 0.10, "output": 0.50},  # PLACEHOLDER
}
EMBEDDING_PRICES = {
    "text-embedding-3-small": 0.02,
}

# Developer-only: set SHOW_COST=1 in .env to show cost in the Streamlit app.
SHOW_COST = os.getenv("SHOW_COST", "0") == "1"  
