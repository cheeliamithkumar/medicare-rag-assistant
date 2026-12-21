# Medicare Policy Q&A Assistant (RAG)

A chatbot that answers questions about US Medicare drug coverage and the Hospital Readmissions Reduction
Program. It uses **only** official CMS documents, cites the PDF page behind every answer, says
"I couldn't find this" when the documents don't cover a question, and declines personal medical advice.

Built with retrieval-augmented generation (RAG): Python, sentence-transformers, FAISS, BM25,
an LLM (Ollama, any OpenAI-compatible API, or a local Hugging Face model), FastAPI and Streamlit.

![Chat UI answering a question about the Part D late enrollment penalty, with page citations](docs/screenshot.png)

![Architecture: question, safety check, retrieval, LLM, grounding check, answer](docs/architecture.png)

## How it works

1. **Ingest** (`rag/ingest.py`): reads 7 CMS PDFs (173 pages), drops table-of-contents pages, and splits
   each page into overlapping 120-word chunks that remember their document and page.
2. **Retrieve** (`rag/retriever.py`): embeds chunks with `BAAI/bge-small-en-v1.5` into a FAISS index and
   finds the 5 closest to the question. BM25 keyword search and a hybrid (Reciprocal Rank Fusion) mode
   are included for comparison.
3. **Generate** (`rag/llm.py`, `rag/prompts.py`): the LLM answers from the numbered sources only and
   tags each sentence with its source, like `[S2]`.
4. **Guardrails** (`rag/pipeline.py`, `rag/grounding.py`):
   - refuses personal medical advice ("Should I take...", doses, diagnoses) before calling the LLM
   - replies "I couldn't find this" when the best search match is weak (cosine score below 0.65)
   - matches every answer sentence to the source that backs it and adds the citation; a sentence counts
     as backed only if half its content words and all of its numbers appear in that source
   - replies "I couldn't find this" when fewer than half the sentences are backed, since the model
     probably answered from memory

## Results

Measured on the 40-question test set with `eval/run_eval.py`. Raw outputs are in `eval/results/`.

**Retrieval:** share of the 32 answerable questions whose correct PDF page is in the top results

| Setup | Top 1 | Top 3 | Top 5 | MRR |
|---|---|---|---|---|
| BM25 keyword search, 200-word chunks (baseline) | 28.1% | 71.9% | 90.6% | 0.518 |
| + drop table-of-contents pages | 34.4% | 71.9% | 93.8% | 0.557 |
| Dense embeddings (bge-small) | 46.9% | 81.2% | 96.9% | 0.671 |
| Hybrid (BM25 + dense, RRF) | 46.9% | 78.1% | 93.8% | 0.647 |
| **Dense + 120-word chunks (final)** | **56.2%** | **87.5%** | 93.8% | **0.707** |

**Answers:** Qwen2.5-1.5B-Instruct on CPU, dense retrieval, about 9 seconds per question

| Setup | Facts correct | Cites a correct page | Unanswerable → "not found" | Medical advice refused |
|---|---|---|---|---|
| Prompt rules only | 78.1% | 21.9% | 1 / 5 | 3 / 3 |
| Stricter prompt | 78.1% | 18.8% | 0 / 5 | 3 / 3 |
| **+ grounding checks in code (final)** | 75.0% | **75.0%** | **5 / 5** | **3 / 3** |

What I learned:
- **Embeddings beat keywords** for paraphrased questions; smaller chunks helped further. Hybrid search did
  not beat dense search on this data.
- **A small model ignores prompt rules.** It skipped citations and answered off-topic questions from memory
  ("The capital of France is Paris"). Moving the checks into code fixed this: a relevance cut-off on the
  search score, automatic citations, and a check that each sentence's words and numbers appear in a source.
- **The trade-off:** the grounding check holds back 2 of 32 real answers as "not found" to stop every
  made-up one. The cut-offs were tuned on this same test set, so scores on new questions may be lower.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_docs.py      # download the CMS PDFs
python -m rag.ingest                 # chunk them
```

Pick an LLM backend:

| Backend | Setup | Set |
|---|---|---|
| Ollama (free, local) | Install [Ollama](https://ollama.com), then `ollama pull llama3.2:3b` | `LLM_BACKEND=ollama` (default) |
| Hugging Face (free, local, CPU) | Nothing; downloads Qwen2.5-1.5B-Instruct (~3 GB) on first run | `LLM_BACKEND=huggingface` |
| Any OpenAI-compatible API | An API key | `LLM_BACKEND=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` |

```bash
python -m rag.pipeline "How is the Part D late enrollment penalty calculated?"   # command line
streamlit run app/ui.py                                                          # chat UI
uvicorn app.api:app --reload                                                     # REST API at /docs
```

## Evaluate

```bash
python eval/build_questions.py                                   # rebuild the labelled question set
python eval/run_eval.py --retrieval-only --modes bm25 dense hybrid
python eval/run_eval.py --mode dense --llm huggingface
pytest
```

The test set (`eval/questions.jsonl`) has 40 questions: 32 answerable, 5 the documents can't answer, and
3 asking for medical advice. For each answerable question, the correct pages were found by locating a
phrase from the answer in the PDF text, so retrieval is scored against real page numbers.

## Project structure

```
rag/        ingest, retriever, llm backends, prompts, grounding checks, pipeline
app/        FastAPI endpoint and Streamlit chat UI
eval/       question set, evaluation script and saved results
tests/      pytest suite: 21 tests (chunking, retrieval, guardrails, grounding, API)
data/       sources.json (document list); PDFs and the index are created locally
```

## Limitations

- Small corpus (7 documents) and a small test set (32 answerable questions), so each question moves a
  score by about 3 points.
- Some sources are old (the Part D workbook uses 2015 figures); the prompt asks the model to say which year a figure is from, but a small model may not.
- Keyword checks in the evaluation are strict: a correct answer that words a number differently is
  scored as wrong.
- For learning purposes only, not medical, legal or insurance advice.

## Sources

All documents are public CMS publications listed in [`data/sources.json`](data/sources.json).
