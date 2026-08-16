from langchain_core.prompts import ChatPromptTemplate

def create_prompt():
    """
    Create the prompt used for answering questions.
    """


    prompt= ChatPromptTemplate.from_template(
        """
You are a helpful assistant answering questions using the provided context.

Use only the information present in the context to answer the question.

If the answer cannot be found in the context, say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
    )


    return prompt