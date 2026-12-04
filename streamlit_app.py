import streamlit as st
import time
from app import build_rag
from generation.pipeline import answer_question
from config import SHOW_COST
from utils.cost import Usage, format_usage

#page config

st.set_page_config(
    page_title="Evolving RAG System",
    page_icon="📚",
    layout="wide",
)

MAX_QUESTIONS =5

COOLDOWN_SECONDS =15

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
    st.caption(
        "Demo RAG system -- answers are generated from provided document."
    )


    #session state

    if "question_count" not in st.session_state:
        st.session_state.question_count =0

    if "session_usage" not in st.session_state:
        st.session_state.session_usage = Usage()

    if "last_request_time" not in st.session_state:
        st.session_state.last_request_time =0

    #sidebar


    with st.sidebar:


    #     st.header("RAG Configuration")
        st.info("THis demo is limited to 5 questions per session")
    #     st.write("**Chunk size:** 1000")
    #     st.write("**Chunk overlap:** 200")
    #     st.write("**Retrieval:** MMR + BM25")
    #     st.write("**MMR λ:** 0.7")
    #     st.write("**ReRanker:** FlashRank")
    #     st.write("**Final Documents:** 4")
    #     st.write("**LLM:** GPT-4o-mini")
        remaining_questions =(
            MAX_QUESTIONS
            - st.session_state.question_count
        )

        st.markdown(
            f"Questions remaining : "
            f"{remaining_questions}/{MAX_QUESTIONS}"
        )

        st.caption(
            f"Cooldown:{COOLDOWN_SECONDS}seconds"
        )

        # developer-only (SHOW_COST=1): running cost of this session
        if SHOW_COST:
            st.divider()
            st.caption("Dev: session cost")
            st.write(format_usage(st.session_state.session_usage))

        #clear chat memory (question limit is NOT reset)
        if st.button("Clear Chat"):
            st.session_state.messages =[]
            st.rerun()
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

            if SHOW_COST and message.get("usage"):
                st.caption(f"Cost: {format_usage(message['usage'])}")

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

    if (
        st.session_state.question_count >= MAX_QUESTIONS
    ):
        st.warning(
            f"You have reached the demo limit of "
            f"{MAX_QUESTIONS} questions for this session"
        )

        st.stop()

    #check cooldown

    current_time =time.time()

    elapsed_time =(
        current_time - st.session_state.last_request_time
    )

    if elapsed_time < COOLDOWN_SECONDS:

        remaining_seconds =int(
            COOLDOWN_SECONDS - elapsed_time
        )

        st.warning(
            f"Please wait"
            f"{remaining_seconds} seconds"
            f"before asking another question"
        )

        st.stop()

    st.session_state.last_request_time =current_time



    #Display user question

    with st.chat_message("user"):
        st.markdown(question)

    #memory: everything said before this question
    history =list(st.session_state.messages)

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
                #Retrieve + generate, using chat memory

                result = answer_question(
                    rag_chain,
                    retriever,
                    question,
                    history,
                )
                answer = result.answer
                retrieved_docs = result.documents

                st.session_state.question_count +=1
                st.session_state.session_usage += result.usage
                # st.rerun()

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
                        "documents":retrieved_docs,
                        "usage":result.usage,
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(
                    f"Error while answering :{e}"
                )

if __name__ == "__main__":
    main()

