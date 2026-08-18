import os 
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL ="text-embedding-3-small"

CHAT_MODEL='gpt-4o-mini'


CHUNK_SIZE= 1000
CHUNK_OVERLAP=200

TOP_K =4

RETRIEVAL_K =10

MMR_LAMBDA =0.7

RERANKER_MODEL= "ms-marco-MiniLM-L-12-v2"