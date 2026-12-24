from hotel_policy_rag.ingest import create_chunks, build_vectorstore
import gradio as gr
from pathlib import Path

DOCS_DIR = str(Path(__file__).parents[2] / "docs")
DB_NAME = str(Path(__file__).parents[2] / "chroma_db")

if not Path(DB_NAME).exists():
    build_vectorstore(create_chunks(DOCS_DIR))

from hotel_policy_rag.answer import answer_question

def to_text(content):
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")

def chat_wrapper(message, history):
    clean = [{"role": m["role"], "content": to_text(m["content"])} for m in history]
    answer, docs = answer_question(message, clean)
    return answer

if __name__ == "__main__":
    gr.ChatInterface(chat_wrapper).launch()

