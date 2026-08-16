from langchain_community.document_loaders import PyPDFLoader


def load_pdf(pdf_path :str):
    """
    Load a PDF and retrun Langchain Document objects
    """
    loader = PyPDFLoader(pdf_path)

    documents =loader.load()

    print(f"Loaded {len(documents)} pages")

    return documents