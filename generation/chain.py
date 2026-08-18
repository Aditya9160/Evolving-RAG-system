from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough ,RunnableLambda
from operator import itemgetter
from config import CHAT_MODEL
from generation.prompt import create_prompt


def format_docs(docs):
    """
    Create retrieved Documents into plain text.
    """

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )

def create_rag_chain():
    """
    Create the basic RAG chain
    """

    prompt= create_prompt()

    model =ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0
    )


    rag_chain = (
        {
            "context": itemgetter("context") | RunnableLambda(format_docs),
            "question":itemgetter("question")
        }
        |prompt
        |model
        |StrOutputParser()
    )

    return rag_chain