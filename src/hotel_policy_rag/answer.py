from pathlib import Path
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document

from dotenv import load_dotenv


load_dotenv(override=True)

MODEL = "gpt-6-luna"
DB_NAME = str(Path(__file__).parents[2] / "chroma_db")


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
RETRIEVAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing Palm Lantern Hotel.
You are chatting with a user about the hotel policies.
Use only the given context to answer any question, don't invent any answer.
If you don't know the answer, say so.
When the context contains the answer, end with one line for each section you used:
Source: Title > Section
Copy the title and section exactly as written in the context, in English.
List only the sections you used. If you don't know the answer, don't add a source.
Context:
{context}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever()
llm = ChatOpenAI(temperature=0, model_name=MODEL, reasoning_effort="none")


def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    question = rewrite_question(question)
    return retriever.invoke(question, k=RETRIEVAL_K)


def combined_question(question: str, history: list[dict] = []) -> str:
    """
    Combine all the user's messages into a single string.
    """
    prior = "\n".join(m["content"] for m in history if m["role"] == "user")
   
    return prior + "\n" + question


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    """
    Answer the given question with RAG; return the answer and the context documents.
    """
    combined = combined_question(question, history)
    docs = fetch_context(combined)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages)
    return response.content, docs

def rewrite_question(question: str) -> str:
    transaltor_prmpt = """
    Your main job is to trnsalate the question to English if it is in other language.
    Don't change the meaning.
    Don't answer te question.
    Return only the translated question.
    """
    messages = [SystemMessage(content=transaltor_prmpt)]
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages)
    return response.content
