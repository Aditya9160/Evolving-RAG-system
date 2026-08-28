import streamlit as st
from app import build_rag

#page config

st.set_page_config(
    page_title="Evolving RAG System",
    page_icon="📚",
    layout="wide",
)

#Build RAG system once

@st.cache_resource

def load_rag():
    """
    Build the RAG pipeline once and reuse it.
    """

    return build_rag()


#main application

def main():

    st.title("Evolving RAG System")
    st.caption(
        "Hybrid BM25 + Vector Retrieval with FlashRank"
    )

    #sidebar


    # with st.sidebar:

    #     st.header("RAG Configuration")

    #     st.write("**Chunk size:** 1000")
    #     st.write("**Chunk overlap:** 200")
    #     st.write("**Retrieval:** MMR + BM25")
    #     st.write("**MMR λ:** 0.7")
    #     st.write("**ReRanker:** FlashRank")
    #     st.write("**Final Documents:** 4")
    #     st.write("**LLM:** GPT-4o-mini")

    #load RAG

    try:
        rag_chain ,retriever =load_rag()

    except Exception as e:
        st.error(
            f"Failed to initiate RAG system: {e}"
        )
        st.stop()

    #chat history

    if "messages" not in st.session_state:
        st.session_state.messages =[]


    #Display previous messages 

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            #show sources for assistant messages
            if message["role"] == "assistant":
                documents =message.get(
                    "documents",[]
                )

                if documents:
                    with st.expander(
                        f"Retrieved documents ({len(documents)})"
                    ):

                        for i ,doc in enumerate(documents ,start=1):

                            page =doc.metadata.get(
                                "page",
                                "N/A"
                            )

                            st.markdown(
                                f"**Document {i} --"
                                f"Page {page}**"
                            )

                            st.write(
                                doc.page_content
                            )

    #user input
    question =st.chat_input(
        "Ask a question about the document...."
    )

    if not question:
        return

    #Display user question

    with st.chat_message("user"):
        st.markdown(question)

    #save user message
    st.session_state.messages.append(
        {
            "role":"user",
            "content": question,
        }
    )

    #Retrieve + Generate
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching and generating answer..."
        ):

            try:
                #Retrieve relevant documents

                retrieved_docs = retriever.invoke(
                    question
                )

                #Generate answer

                answer = rag_chain.invoke(
                    {
                        "question": question,
                        "context":retrieved_docs,
                    }
                )

                #Display answer 
                st.markdown(answer)

                #Display retrieved documents
                with st.expander(
                    f"Retrieved documents"
                    f"({len(retrieved_docs)})"
                ):
                    for i, doc in enumerate(retrieved_docs,start=1):

                        page =doc.metadata.get(
                            "page",
                            "N/A"
                        )

                        st.markdown(
                            f"**Document {i}--"
                            f"Page {page}**"
                        )

                        st.write(
                            doc.page_content
                        )

                #save assistant response
                st.session_state.messages.append(
                    {
                        "role":"assistant",
                        "content":answer,
                        "document":retrieved_docs,
                    }
                )
            except Exception as e:
                st.error(
                    f"Error while answering :{e}"
                )

if __name__ == "__main__":
    main()

