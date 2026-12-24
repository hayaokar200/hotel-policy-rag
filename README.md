# Hotel Policy RAG

A chatbot that answers guest questions about a hotel's policies. Guests can write in English, Standard Arabic, Gulf or Levantine dialect, or Arabizi (Arabic in Latin letters). It answers only from the hotel's documents, names the section it used, and says so when the documents don't have the answer.

Palm Lantern Hotel and its policies are invented for this project.

## Example questions

| Guest asks | Meaning | Section that answers it |
| --- | --- | --- |
| طفل عمر ٣ سنين مجاني ولا لا؟ | Is a 3-year-old free? | Age groups and children staying free |
| أقدر أدخن في البلكونة؟ | Can I smoke on the balcony? | Smoking rules and quiet hours |
| el wifi b flos wala balash? | Is the Wi-Fi paid or free? | Parking and Wi-Fi |
| فيني جيب معي قطتي؟ | Can I bring my cat? | None: the bot should say it doesn't know |

## How it works

```text
Guest question (any language)
  → an LLM rewrites it in English, the language of the documents
  → vector search returns the 10 closest sections
  → an LLM answers from those sections only and cites the ones it used
```

- **Chunking:** each `##` section of the 5 Markdown files is one chunk (25 in total). Every chunk starts with its document title and section name, so a short rule keeps its context.
- **Search:** OpenAI `text-embedding-3-small` embeddings stored in Chroma.
- **Answers:** `gpt-6-luna` through LangChain, with a Gradio chat page.

## Results

Measured on 100 test questions: 31 Gulf Arabic, 28 English, 19 Standard Arabic, 15 Levantine Arabic and 7 Arabizi. Of these, 87 are labeled with the sections that answer them, and 13 have no answer in the documents.

**Search** (87 questions)

| Metric | Score | Meaning |
| --- | --- | --- |
| hit@1 | 0.77 | The first result is a correct section |
| recall@3 | 0.92 | Share of the correct sections in the top 3 |
| recall@10 | 1.00 | Share of the correct sections sent to the LLM |
| MRR | 0.86 | How high the first correct section is ranked |

**Answers** (scored by an LLM judge against reference answers)

| Metric | First prompt | Stricter prompt | With citations (current) |
| --- | --- | --- | --- |
| Accuracy | 4.63 / 5 | 4.72 / 5 | 4.75 / 5 |
| Completeness | 4.72 / 5 | 4.72 / 5 | 4.72 / 5 |
| Relevance | 4.66 / 5 | 4.68 / 5 | 4.83 / 5 |
| Says "I don't know" when it should | 12 of 13 | 13 of 13 | 13 of 13 |

The first prompt let the model decide when to use the documents. The stricter one tells it to use only the documents. The accuracy differences are small and could be noise. The judge does not check whether the citations are correct.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
git clone https://github.com/hayaokar200/hotel-policy-rag.git
cd hotel-policy-rag
uv sync
echo "OPENAI_API_KEY=your-key" > .env
```

Start the chatbot. The first start builds the vector database from `docs/`.

```bash
uv run python -m hotel_policy_rag.app
```

Start the evaluation dashboard. It needs the vector database, so start the chatbot once first. A full answer test makes about 300 LLM calls.

```bash
uv run python -m hotel_policy_rag.evaluator_app
```

After changing the files in `docs/`, delete `chroma_db/` and start the chatbot again to rebuild the database.

## Project structure

```text
docs/                    the 5 policy documents
evals/questions.jsonl    100 test questions with correct sections and reference answers
evals/*_runs.csv         scores of each evaluation run
src/hotel_policy_rag/
  ingest.py              splits the documents and builds the vector database
  answer.py              rewrites the question, searches and answers
  app.py                 chat page
  evaluate.py            search metrics and LLM judge
  evaluator_app.py       evaluation dashboard
```

## Limits

- The test questions were mostly written by an LLM that had read the documents, so real guest messages are likely to be harder.
- An LLM judge gave the answer scores, and it can make mistakes.
- The collection is small: 10 of 25 sections go to the LLM each time, which makes a high recall@10 easier to reach than with a large collection.
- In a long chat, earlier questions are added to the search, so changing the topic can bring back unrelated sections.
