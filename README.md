# Medicare Policy Q&A Assistant

Ask a question about Medicare drug coverage or hospital readmission penalties, and get a short answer
with a link to the exact PDF page it came from.

![The chat UI answering a question about the Part D late enrollment penalty, with page citations](docs/screenshot.png)

## Why I built this

In an earlier project I analysed 6.3 million synthetic Medicare claims
([medicare-claims-pipeline](https://github.com/cheeliamithkumar/medicare-claims-pipeline)). The numbers were
the easy part. Understanding the rules behind them was harder. Answers to simple questions like "how is the
late enrollment penalty worked out?" sit somewhere inside 80-page CMS manuals.

So I wanted to build a chatbot that reads those documents for you. I had two rules for it:

1. **Only answer from the documents.** Every answer has to point to a page you can check.
2. **Say "I don't know" when it doesn't know.** A confident wrong answer about health coverage is worse
   than no answer.

The second rule turned out to be the hard one.

## How it works

![How a question flows through the system](docs/architecture.png)

1. **Reading the PDFs** (`rag/ingest.py`): 7 public CMS documents, 173 pages in all. Each page is cut into
   overlapping 120-word pieces, and every piece remembers which document and page it came from.
2. **Finding the right pages** (`rag/retriever.py`): each piece is turned into an embedding with
   `BAAI/bge-small-en-v1.5` and stored in FAISS. A question is matched against them, and the 5 closest
   pieces are passed on.
3. **Writing the answer** (`rag/llm.py`, `rag/prompts.py`): an LLM writes a short answer using only those
   5 pieces.
4. **Checking the answer** (`rag/pipeline.py`, `rag/grounding.py`): this is the part I spent the most
   time on. More on it below.

## What I tried, and what actually worked

I wrote 40 test questions from the documents before tuning anything: 32 the documents can answer, 5 they
can't, and 3 that ask for medical advice. For each answerable one I copied a phrase from the PDF, so I
knew exactly which page should come back. Every change below was measured against that set.

### Step 1: getting the right page

I started with plain keyword search (BM25). The right page was in the top 3 results 72% of the time,
but it came first only 28% of the time.

Looking at the misses, the table-of-contents pages kept winning. Of course they did: a contents page
mentions every topic in the document. Dropping them helped a little. Switching to embeddings helped a
lot, because people don't phrase questions the way CMS phrases its manuals. Smaller chunks helped again.

| What I changed | Right page first | In top 3 | In top 5 | MRR |
|---|---|---|---|---|
| Keyword search, 200-word chunks (starting point) | 28.1% | 71.9% | 90.6% | 0.518 |
| + skip table-of-contents pages | 34.4% | 71.9% | 93.8% | 0.557 |
| Embeddings instead of keywords | 46.9% | 81.2% | 96.9% | 0.671 |
| Embeddings + keywords combined (hybrid) | 46.9% | 78.1% | 93.8% | 0.647 |
| **Embeddings + 120-word chunks (what I kept)** | **56.2%** | **87.5%** | 93.8% | **0.707** |

I expected the hybrid version to win, since that's the usual advice. On these documents it didn't, so I
left it as an option instead of the default.

### Step 2: getting honest answers

I used Qwen2.5-1.5B-Instruct, a small model that runs on a normal CPU (about 9 seconds per answer). My
first prompt told it clearly: cite your sources, and say "I couldn't find this" if the sources don't
answer the question.

It mostly ignored both. The facts were usually right, but only 22% of answers cited a correct page. Worse,
it answered 4 of the 5 questions it should have said it couldn't find.

My first fix was a stricter prompt. That made things *worse*: citations dropped to 19%, and it answered all
5 of those questions. My favourite: asked "What is the capital of France?", it replied "The capital of
France is Paris. [S1]", complete with a made-up citation.

That was the main lesson of the project: **you can't rely on a small model to follow rules, so check its
work in code.** I added three checks:

- **Is the topic even in the documents?** If the best search match scores below 0.65, the bot says
  "I couldn't find this" without asking the model at all. Every real question scored above 0.68;
  "capital of France" scored 0.45.
- **Where did each sentence come from?** Each sentence of the answer is matched to the source that shares
  the most words with it, and gets that citation. A sentence only counts as backed if at least half of its
  words, and **every number in it**, appear in that source. The number check matters: it's what caught the
  model inventing a "$3.00" premium that appears nowhere in the documents.
- **Is most of the answer backed?** If fewer than half the sentences are, the model probably answered from
  memory, so the bot says "I couldn't find this" instead.

| Version | Facts correct | Cites a correct page | Unanswerable → "I couldn't find this" | Medical advice refused |
|---|---|---|---|---|
| First prompt | 78.1% | 21.9% | 1 of 5 | 3 of 3 |
| Stricter prompt | 78.1% | 18.8% | 0 of 5 | 3 of 3 |
| **Stricter prompt + checks in code (what I kept)** | 75.0% | **75.0%** | **5 of 5** | **3 of 3** |

2 of the 32 real questions now get "I couldn't find this". One of those is a win: it's the question where
the model invented the "$3.00" premium (the right answer is $0). The other is a real cost: the model gave
the right answer, then added two sentences of its own that the check couldn't match to any source, so the
whole answer was held back. I think that's the right trade for a health-related tool, but it is a trade.

Medical-advice questions ("Should I take ibuprofen for my back pain?") never reach the model. A simple
pattern check catches them first and points people to their doctor or 1-800-MEDICARE.

## Running it yourself

```bash
pip install -r requirements.txt
python scripts/download_docs.py
python -m rag.ingest
```

Then choose which LLM to use:

| Option | What you need | Setting |
|---|---|---|
| Ollama (free, on your computer) | Install [Ollama](https://ollama.com), then run `ollama pull llama3.2:3b` | `LLM_BACKEND=ollama` (default) |
| Hugging Face (free, on your computer) | Nothing. It downloads Qwen2.5-1.5B-Instruct (~3 GB) the first time | `LLM_BACKEND=huggingface` |
| Any OpenAI-compatible API | An API key | `LLM_BACKEND=openai`, plus `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` |

```bash
python -m rag.pipeline "How is the Part D late enrollment penalty calculated?"   # one question
streamlit run app/ui.py                                                          # chat UI
uvicorn app.api:app --reload                                                     # API, docs at /docs
```

To repeat my measurements:

```bash
python eval/run_eval.py --retrieval-only --modes bm25 dense hybrid
python eval/run_eval.py --mode dense --llm huggingface
pytest      # 21 tests
```

Every run I mention above is saved in `eval/results/`, so you can see the actual answers, not just the
scores.

## What's where

```
rag/        reading PDFs, search, LLM options, prompt, answer checks
app/        FastAPI endpoint and Streamlit chat UI
eval/       the 40 test questions, the evaluation script and saved results
tests/      21 pytest tests
data/       the list of source documents (PDFs are downloaded locally)
```

## Honest limitations

- **The test set is small.** With 32 answerable questions, one question moves a score by about 3 points.
- **I tuned the cut-offs on the same questions I test with.** Expect somewhat lower scores on new questions.
  A separate held-out set is the next thing I'd add.
- **Some documents are old.** The Part D workbook uses 2015 figures. The prompt asks the model to mention
  the year, but a small model doesn't always do it.
- **The scoring is strict.** An answer counts as correct only if it contains specific keywords, so a right
  answer worded differently can be marked wrong.
- **This is a learning project.** It isn't medical, legal or insurance advice.

## Sources

All 7 documents are public CMS publications. The full list with links is in
[`data/sources.json`](data/sources.json).
