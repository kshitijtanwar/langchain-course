from multiprocessing import context
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from operator import itemgetter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def format_docs(docs):
    """Format the retrieved documents into a string for the prompt."""
    return "\n\n".join([doc.page_content for doc in docs])


def main():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite", temperature=0, max_tokens=512
    )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        output_dimensionality=1536,
    )

    vectorStore = PineconeVectorStore(
        index_name=os.environ.get("INDEX_NAME"), embedding=embeddings
    )
    retriever = vectorStore.as_retriever(search_kwargs={"k": 3})

    prompt_template = ChatPromptTemplate.from_template(
        """Only answer the question based on the context below.
        {context}
        Question: {question}
        Provide a detailed answer:
        """
    )

    query = "what is Pinecone in machine learning?"

    chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    result = chain.invoke({"question": query})
    print(f"Question: {query}")
    print("\nAnswer:\n")
    print(result)


if __name__ == "__main__":
    main()
