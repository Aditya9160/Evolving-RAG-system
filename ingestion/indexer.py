import hashlib
import json
import os

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, INDEX_DIR, OPENAI_TIMEOUT, OPENAI_MAX_RETRIES
from utils.cost import estimate_embedding_cost

FINGERPRINT_FILE = "fingerprint.json"


def create_embeddings():
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        timeout=OPENAI_TIMEOUT,
        max_retries=OPENAI_MAX_RETRIES,
    )


def create_vector_store(chunks):
    """
    Create embeddings for chunks and store them in FAISS
    """
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=create_embeddings(),
    )

    tokens, cost = estimate_embedding_cost(chunks)
    print(f"FAISS vector store created (indexing ~{tokens:,} tokens, ~${cost:.5f})")

    return vector_store


def index_fingerprint(pdf_path):
    """
    Everything that changes the index: the PDF bytes, the embedding model
    and the chunk settings. If any of them change, the index is rebuilt.
    """
    with open(pdf_path, "rb") as file:
        pdf_hash = hashlib.sha256(file.read()).hexdigest()
    return {
        "pdf_sha256": pdf_hash,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


def load_or_create_vector_store(chunks, pdf_path, index_dir=INDEX_DIR):
    """
    Load the saved FAISS index if it was built from this exact PDF and these
    settings; otherwise embed the chunks (costs money) and save the index.
    """
    fingerprint = index_fingerprint(pdf_path)
    fingerprint_path = os.path.join(index_dir, FINGERPRINT_FILE)

    if os.path.exists(fingerprint_path):
        with open(fingerprint_path, "r", encoding="utf-8") as file:
            saved = json.load(file)
        if saved == fingerprint:
            # The index files are pickled; only load ones this app wrote itself.
            vector_store = FAISS.load_local(
                index_dir,
                create_embeddings(),
                allow_dangerous_deserialization=True,
            )
            print(f"Loaded saved FAISS index from {index_dir} (no embedding cost)")
            return vector_store
        print("PDF or index settings changed, rebuilding the FAISS index")

    vector_store = create_vector_store(chunks)
    vector_store.save_local(index_dir)
    # Written last, so a half-saved index is never treated as valid.
    with open(fingerprint_path, "w", encoding="utf-8") as file:
        json.dump(fingerprint, file, indent=2)
    print(f"Saved FAISS index to {index_dir}")
    return vector_store
