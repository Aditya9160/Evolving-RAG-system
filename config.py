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