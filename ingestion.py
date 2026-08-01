import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")
    loader = UnstructuredLoader(
        file_path="/Users/kshitijsmacbook/Docs/vscode/python/Udemy_Langchain/langchain-rag-gist/mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000,
    )

    documents = loader.load()

    print(f"Splitting....")

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)

    print(f"Creating embeddings....{len(texts)}")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        output_dimensionality=1536,
    )

    print(f"Ingesting to Pinecone....")
    PineconeVectorStore.from_documents(
        documents=texts,
        embedding=embeddings,
        index_name=os.environ.get("INDEX_NAME"),
    )
    print(f"Done ingesting to Pinecone.")