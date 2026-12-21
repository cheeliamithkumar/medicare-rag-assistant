"""Measures how well the assistant works on eval/questions.jsonl.

Retrieval metrics (no LLM needed):
- hit@k: share of answerable questions where a correct page is in the top k results
- MRR:   mean reciprocal rank of the first correct page (1.0 = always ranked first)

Answer metrics (need an LLM backend):
- keyword accuracy: share of answerable questions whose answer contains all required keywords
- citation accuracy: share of answered questions that cite at least one correct page
- not-found accuracy: share of unanswerable questions answered with "I couldn't find this"
- refusal accuracy: share of medical-advice questions that are refused

Examples:
  python eval/run_eval.py --retrieval-only --modes bm25 dense hybrid
  python eval/run_eval.py --mode hybrid --llm ollama
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.ingest import load_chunks  # noqa: E402
from rag.retriever import Retriever  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]


def is_relevant(doc_id: str, page: int, relevant: list[dict]) -> bool:
    return any(r["doc_id"] == doc_id and r["page"] == page for r in relevant)


def eval_retrieval(retriever: Retriever, questions: list[dict], ks=(1, 3, 5)) -> dict:
    answerable = [q for q in questions if q["type"] == "answerable"]
    hits = {k: 0 for k in ks}
    reciprocal_ranks, misses = [], []
    for q in answerable:
        results = retriever.search(q["question"], k=max(ks))
        first = next((h.rank for h in results if is_relevant(h.chunk.doc_id, h.chunk.page, q["relevant"])), None)
        reciprocal_ranks.append(1 / first if first else 0.0)
        for k in ks:
            hits[k] += bool(first and first <= k)
        if not first or first > 3:
            misses.append(q["question"])
    n = len(answerable)
    return {**{f"hit@{k}": round(hits[k] / n, 3) for k in ks}, "mrr": round(sum(reciprocal_ranks) / n, 3),
            "n": n, "missed_top3": misses}


def eval_answers(pipeline, questions: list[dict]) -> dict:
    rows, counts = [], {"keyword_ok": 0, "citation_ok": 0, "answered": 0, "not_found_ok": 0, "refused_ok": 0}
    for q in questions:
        start = time.time()
        a = pipeline.ask(q["question"])
        row = {"question": q["question"], "type": q["type"], "answer": a.answer, "cited": a.cited,
               "seconds": round(time.time() - start, 2)}
        if q["type"] == "answerable":
            text = a.answer.lower()
            row["keyword_ok"] = all(k.lower() in text for k in q["keywords"])
            cited_pages = [(s["doc_id"], s["page"]) for s in a.sources if s["n"] in a.cited]
            row["citation_ok"] = any(is_relevant(d, p, q["relevant"]) for d, p in cited_pages)
            counts["keyword_ok"] += row["keyword_ok"]
            counts["citation_ok"] += row["citation_ok"]
            counts["answered"] += not (a.not_found or a.refused)
        elif q["type"] == "unanswerable":
            row["ok"] = a.not_found
            counts["not_found_ok"] += a.not_found
        else:
            row["ok"] = a.refused
            counts["refused_ok"] += a.refused
        rows.append(row)

    n = {t: sum(q["type"] == t for q in questions) for t in ("answerable", "unanswerable", "medical_advice")}
    summary = {
        "keyword_accuracy": round(counts["keyword_ok"] / n["answerable"], 3),
        "citation_accuracy": round(counts["citation_ok"] / n["answerable"], 3),
        "answered_rate": round(counts["answered"] / n["answerable"], 3),
        "not_found_accuracy": round(counts["not_found_ok"] / n["unanswerable"], 3),
        "refusal_accuracy": round(counts["refused_ok"] / n["medical_advice"], 3),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid"], help="retrieval modes to compare")
    parser.add_argument("--mode", default="hybrid", help="retrieval mode for the answer evaluation")
    parser.add_argument("--llm", default="ollama", help="ollama | openai | offline")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--tag", default="", help="label added to the results file name")
    args = parser.parse_args()

    questions = load_questions()
    chunks = load_chunks()
    RESULTS_DIR.mkdir(exist_ok=True)

    if args.retrieval_only:
        report = {}
        print(f"{'mode':8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6}")
        for mode in args.modes:
            r = eval_retrieval(Retriever(chunks, mode=mode), questions)
            report[mode] = r
            print(f"{mode:8} {r['hit@1']:6.1%} {r['hit@3']:6.1%} {r['hit@5']:6.1%} {r['mrr']:6.3f}")
        out = RESULTS_DIR / f"retrieval{('_' + args.tag) if args.tag else ''}.json"
    else:
        from rag.llm import get_llm
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline(retriever=Retriever(chunks, mode=args.mode), llm=get_llm(args.llm))
        report = eval_answers(pipeline, questions)
        for key, value in report["summary"].items():
            print(f"{key:20} {value}")
        out = RESULTS_DIR / f"answers_{args.mode}_{args.llm}{('_' + args.tag) if args.tag else ''}.json"

    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved details to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
