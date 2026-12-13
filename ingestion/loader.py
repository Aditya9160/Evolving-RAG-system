import logging

from langchain_community.document_loaders import PyPDFLoader

logger = logging.getLogger(__name__)


def load_pdf(pdf_path: str):
    """
    Load a PDF and return LangChain Document objects (one per page).
    """
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    logger.info("Loaded %d pages from %s", len(documents), pdf_path)

    return documents
