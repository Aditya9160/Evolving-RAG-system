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

# Evaluation document: the RAGAS question set (data/evaluation/QA_dataset.csv)
# is written for this PDF. It is used only by evaluation/eval.py, never by the
# app. Its FAISS index is saved and rebuilt only when the PDF or settings change.
EVAL_PDF_PATH = "data/documents/blackbook.pdf"
EVAL_INDEX_DIR = "data/indexes/eval"

# OpenAI calls: seconds before giving up, and automatic retries
# (the client backs off between retries on timeouts and rate limits)
OPENAI_TIMEOUT = 60
OPENAI_MAX_RETRIES = 3

# Server-side usage limits for the Streamlit demo. These live in server memory,
# so refreshing the page does not reset them (a server restart does).
QUESTIONS_PER_IP_PER_DAY = 10
QUESTIONS_PER_DAY_TOTAL = 200

# User PDF upload (Streamlit). Uploaded PDFs are indexed for that browser
# session only and never saved to disk.
MAX_UPLOAD_MB = 20               # keep in sync with .streamlit/config.toml maxUploadSize
MAX_UPLOAD_PAGES = 300
UPLOADS_PER_IP_PER_DAY = 3
UPLOADS_PER_DAY_TOTAL = 50       # caps total embedding spend from uploads
MIN_PDF_TEXT_CHARS = 200         # less extractable text than this = probably a scanned PDF

# Logging: console + logs/app.log. Set LOG_LEVEL=DEBUG in .env for retrieval details.
LOG_DIR = "logs"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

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

# Users see the cost of each answer, of indexing their PDF, and the session
# total in the Streamlit app. Set SHOW_COST=0 in .env to hide it.
SHOW_COST = os.getenv("SHOW_COST", "1") == "1"  
