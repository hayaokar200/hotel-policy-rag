"""Evaluation dashboard. Run with: uv run python -m hotel_policy_rag.evaluator_app"""

from datetime import datetime

import gradio as gr
import pandas as pd

from hotel_policy_rag.evaluate import QUESTIONS_FILE, evaluate_answer, evaluate_retrieval, load_questions

RETRIEVAL_RUNS = QUESTIONS_FILE.parent / "retrieval_runs.csv"
ANSWER_RUNS = QUESTIONS_FILE.parent / "answer_runs.csv"


def card(label: str, value: str, share: float, help_text: str) -> str:
    """One metric box. share is the score from 0 to 1 and sets the color."""
    if share >= 0.9:
        color, word = "#15803d", "Good"
    elif share >= 0.7:
        color, word = "#b45309", "Needs work"
    else:
        color, word = "#b91c1c", "Weak"
    return (
        f'<div style="flex:1;min-width:170px;padding:14px;border-radius:8px;background:#f8fafc;'
        f'border-left:5px solid {color};color:#1e293b">'
        f'<div style="font-size:14px">{label}</div>'
        f'<div style="font-size:28px;font-weight:700;color:{color}">{value}</div>'
        f'<div style="font-size:13px;color:{color}">{word}</div>'
        f'<div style="font-size:13px;color:#475569">{help_text}</div></div>'
    )


def cards(*items: str) -> str:
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px">{"".join(items)}</div>'


def load_runs(path) -> pd.DataFrame | None:
    """Past runs, newest first."""
    return pd.read_csv(path).iloc[::-1] if path.exists() else None


def save_run(path, label: str, metrics: dict) -> pd.DataFrame:
    row = {"Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "What changed": label.strip() or "(no label)", **metrics}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return load_runs(path)


def run_retrieval(label, progress=gr.Progress()):
    questions = [q for q in load_questions() if q.gold]
    rows = []
    for q in progress.tqdm(questions, desc="Searching"):
        score = evaluate_retrieval(q)
        rows.append({
            "Question": q.question,
            "Language": q.language,
            "First gold rank": score.first_gold_rank or "not found",
            "hit@1": score.hit_at_1,
            "recall@3": round(score.recall_at_3, 2),
            "recall (all sent)": round(score.recall_all, 2),
            "MRR": round(score.reciprocal_rank, 2),
            "Top 3 sections": " | ".join(score.sections[:3]),
        })
    df = pd.DataFrame(rows)
    mean = df[["hit@1", "recall@3", "recall (all sent)", "MRR"]].mean().round(2)

    html = cards(
        card("hit@1", f"{mean['hit@1']:.2f}", mean["hit@1"], "Is the first result correct?"),
        card("recall@3", f"{mean['recall@3']:.2f}", mean["recall@3"], "Share of correct sections in the top 3"),
        card("recall (all sent)", f"{mean['recall (all sent)']:.2f}", mean["recall (all sent)"],
             "Share of correct sections the LLM receives"),
        card("MRR", f"{mean['MRR']:.2f}", mean["MRR"], "How high the first correct section is"),
    )
    by_language = df.groupby("Language", as_index=False)["MRR"].mean()
    runs = save_run(RETRIEVAL_RUNS, label, {"Questions": len(df), **mean.to_dict()})
    return html, by_language, df, runs


def run_answers(label, progress=gr.Progress()):
    rows = []
    for q in progress.tqdm(load_questions(), desc="Answering and judging"):
        answer, score = evaluate_answer(q)
        rows.append({
            "Question": q.question,
            "Language": q.language,
            "In docs?": "yes" if q.gold else "no",
            "Don't know?": "yes" if score.said_dont_know else "no",
            "Accuracy": score.accuracy,
            "Completeness": score.completeness,
            "Relevance": score.relevance,
            "Judge feedback": score.feedback,
            "Answer": answer,
        })
    df = pd.DataFrame(rows)

    # Unanswerable questions are scored only on honesty, so they don't distort the averages.
    answerable = df[df["In docs?"] == "yes"]
    unanswerable = df[df["In docs?"] == "no"]
    mean = answerable[["Accuracy", "Completeness", "Relevance"]].mean().round(2)
    honest = int((unanswerable["Don't know?"] == "yes").sum())
    total = len(unanswerable)

    items = [
        card("Accuracy", f"{mean['Accuracy']:.2f} / 5", mean["Accuracy"] / 5, "Are the facts right?"),
        card("Completeness", f"{mean['Completeness']:.2f} / 5", mean["Completeness"] / 5, "Is anything important missing?"),
        card("Relevance", f"{mean['Relevance']:.2f} / 5", mean["Relevance"] / 5, "Does it stay on the question?"),
    ]
    if total:
        items.append(card("Honest \"I don't know\"", f"{honest} of {total}", honest / total,
                          "Admits it when the documents have no answer"))
    by_language = answerable.groupby("Language", as_index=False)["Accuracy"].mean()
    runs = save_run(ANSWER_RUNS, label, {
        "Questions": len(df), **mean.to_dict(), "Honest I don't know": f"{honest} of {total}",
    })
    return cards(*items), by_language, df, runs


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Hotel Policy RAG evaluation") as app:
        gr.Markdown("# Hotel Policy RAG evaluation\nChange one thing, describe it below, run the tests, and compare with earlier runs.")
        label = gr.Textbox(label="What changed in this run?", placeholder="baseline")

        with gr.Tab("1. Search"):
            search_button = gr.Button("Test the search", variant="primary")
            search_cards = gr.HTML()
            search_rows = gr.Dataframe(
                label="Each question", wrap=True, column_widths=[260, 100, 110, 90, 110, 120, 80, 420]
            )
            search_runs = gr.Dataframe(label="All runs, newest first", value=lambda: load_runs(RETRIEVAL_RUNS))
            search_chart = gr.BarPlot(x="Language", y="MRR", title="MRR by language", y_lim=[0, 1], height=260)

        with gr.Tab("2. Answers"):
            answer_button = gr.Button("Test the answers", variant="primary")
            answer_cards = gr.HTML()
            answer_rows = gr.Dataframe(
                label="Each question", wrap=True, column_widths=[230, 100, 90, 110, 110, 140, 120, 300, 420]
            )
            answer_runs = gr.Dataframe(label="All runs, newest first", value=lambda: load_runs(ANSWER_RUNS))
            answer_chart = gr.BarPlot(x="Language", y="Accuracy", title="Accuracy by language", y_lim=[0, 5], height=260)

        search_button.click(run_retrieval, label, [search_cards, search_chart, search_rows, search_runs])
        answer_button.click(run_answers, label, [answer_cards, answer_chart, answer_rows, answer_runs])
    return app


if __name__ == "__main__":
    build_app().launch(inbrowser=True)
