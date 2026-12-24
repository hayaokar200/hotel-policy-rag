import os
from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-6-luna"

DB_NAME = str(Path(__file__).parents[2] / "chroma_db")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def create_chunks(docs_dir):
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    folder_docs = loader.load()
    headers_to_split_on = [
        ("#", "title"),
        ("##", "section"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=True
    )
    chunks = []

    for doc in folder_docs:
        file_chunks = splitter.split_text(doc.page_content)

        for chunk in file_chunks:
            chunk.page_content = chunk.metadata["title"] + " > " + chunk.metadata["section"] +  " > " +chunk.page_content
            chunk.metadata.update(doc.metadata)

        chunks.extend(file_chunks)
    return chunks

def build_vectorstore(chunks):
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()
    
    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=DB_NAME
    )

    collection = vectorstore._collection
    count = collection.count()

    sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    dimensions = len(sample_embedding)
    print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")
    return vectorstore