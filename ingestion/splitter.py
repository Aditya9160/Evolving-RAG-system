from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP


def spilt_documents(documents):
    """
    Split documents into smaller chunks fr retrieval
    """

    splitter =RecursiveCharacterTextSplitter(
        chunk_size= CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks= splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    return chunks