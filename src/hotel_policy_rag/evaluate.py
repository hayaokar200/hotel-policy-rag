"""Score the RAG system: did the search find the right sections, and is the answer good?"""

from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from hotel_policy_rag.answer import answer_question, fetch_context, vectorstore

QUESTIONS_FILE = Path(__file__).parents[2] / "evals" / "questions.jsonl"
JUDGE_MODEL = "gpt-6-luna"

JUDGE_PROMPT = """
You are a strict evaluator of a hotel policy assistant.
Compare the assistant's answer with the reference answer.
The two may be in different languages: judge the meaning, not the language.
Any answer that contradicts the reference must get accuracy 1.
"""


class EvalQuestion(BaseModel):
    question: str
    language: str
    gold: list[str]  # correct section names; empty = the documents have no answer
    reference_answer: str


class RetrievalScore(BaseModel):
    hit_at_1: float
    recall_at_3: float
    recall_all: float  # recall over every chunk the LLM receives
    reciprocal_rank: float
    first_gold_rank: int | None
    sections: list[str]


class AnswerScore(BaseModel):
    feedback: str = Field(description="One or two sentences explaining the scores")
    accuracy: Literal[1, 2, 3, 4, 5] = Field(
        description="Is it factually correct compared with the reference? 1 = wrong, 5 = fully correct"
    )
    completeness: Literal[1, 2, 3, 4, 5] = Field(
        description="Does it include all the information in the reference? 1 = almost nothing, 5 = everything"
    )
    relevance: Literal[1, 2, 3, 4, 5] = Field(
        description="Does it answer the question without unrelated information? 1 = off-topic, 5 = fully on point"
    )
    said_dont_know: bool = Field(
        description="True if the assistant says it does not know or has no information that answers the question"
    )


judge = ChatOpenAI(model=JUDGE_MODEL, temperature=0, reasoning_effort="none").with_structured_output(AnswerScore)


def load_questions() -> list[EvalQuestion]:
    """Read the test questions and check that every gold section exists in the vector store."""
    lines = QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
    questions = [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]

    known = {metadata["section"] for metadata in vectorstore.get()["metadatas"]}
    for q in questions:
        unknown = set(q.gold) - known
        if unknown:
            raise ValueError(f"Gold sections not found in the vector store: {unknown} (question: {q.question})")
    return questions


def score_retrieval(sections: list[str], gold: list[str]) -> RetrievalScore:
    """Compare the retrieved sections (best first) with the gold sections."""
    first = next((rank for rank, section in enumerate(sections, start=1) if section in gold), None)
    return RetrievalScore(
        hit_at_1=float(first == 1),
        recall_at_3=len(set(sections[:3]) & set(gold)) / len(gold),
        recall_all=len(set(sections) & set(gold)) / len(gold),
        reciprocal_rank=1 / first if first else 0.0,
        first_gold_rank=first,
        sections=sections,
    )


def evaluate_retrieval(q: EvalQuestion) -> RetrievalScore:
    """Run the real search. Only for questions that have gold sections."""
    docs = fetch_context(q.question)
    return score_retrieval([doc.metadata["section"] for doc in docs], q.gold)


def evaluate_answer(q: EvalQuestion) -> tuple[str, AnswerScore]:
    """Run the full RAG system, then let the judge score its answer."""
    answer, _ = answer_question(q.question)
    score = judge.invoke([
        SystemMessage(content=JUDGE_PROMPT),
        HumanMessage(content=(
            f"Question:\n{q.question}\n\n"
            f"Assistant's answer:\n{answer}\n\n"
            f"Reference answer:\n{q.reference_answer}"
        )),
    ])
    return answer, score
