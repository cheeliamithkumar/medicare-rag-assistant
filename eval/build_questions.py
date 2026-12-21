"""Builds eval/questions.jsonl from the hand-written questions below.

Each answerable question has:
- evidence: a short phrase (or list of phrases) copied from the PDFs that answers it. The script finds every
  (document, page) containing one of those phrases, and those pages become the "correct" pages for retrieval scoring.
- keywords: words a correct answer must contain (checked case-insensitively).

Run:  python eval/build_questions.py
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag import config  # noqa: E402
from rag.ingest import clean_text, load_sources  # noqa: E402

ANSWERABLE = [
    ("What drugs are excluded from Medicare Part D coverage by law?", ["used to promote fertility", "Drugs for anorexia, weight loss, or weight gain"], ["weight loss", "fertility", "cosmetic"]),
    ("How is the Part D late enrollment penalty calculated?", "1% penalty rate times the national base beneficiary premium", ["1%", "national base beneficiary premium"]),
    ("How soon must I join a drug plan after my creditable coverage ends to avoid a penalty?", "within 63 days after your other drug coverage ends", ["63 days"]),
    ("How long is the Initial Enrollment Period for Part D?", "7-month Initial Enrollment Period", ["7-month"]),
    ("What is step therapy?", "Step therapy is a type of coverage rule", ["less expensive"]),
    ("What does prior authorization mean in a Medicare drug plan?", "must first show the plan you have a medically necessary need", ["medically necessary"]),
    ("How many drugs must each formulary category or class include?", "Each category or class must include at least two drugs", ["two"]),
    ("Who must develop and review a Part D plan's formulary?", "formulary must be developed and reviewed by a P&T committee", ["P&T"]),
    ("In 2015, what share of the cost did people pay for brand-name drugs in the coverage gap?", "you pay 45% for covered brand-name drugs", ["45%"]),
    ("In 2015, how much out-of-pocket spending got a person out of the coverage gap?", "once you’ve paid $4,700 out of pocket", ["$4,700"]),
    ("Does the monthly drug plan premium count toward TrOOP costs?", "These payments don’t count toward your TrOOP costs", ["premium"]),
    ("Which part of Medicare covers insulin and injection supplies like syringes at home?", "Insulin and injection supplies (syringes, needles, alcohol swabs, and gauze)", ["Part D"]),
    ("Which part of Medicare covers flu and pneumococcal vaccines?", "pneumococcal pneumonia, influenza", ["Part B"]),
    ("For someone in hospice, which part covers drugs for pain relief and symptom control?", "Drugs for symptom control or pain relief", ["Part A"]),
    ("Who covers immunosuppressive drugs after a Medicare-covered transplant?", "Immunosuppressive drugs for a person who received a Medicare-covered transplant", ["Part B"]),
    ("What is the Hospital Readmissions Reduction Program?", "value-based purchasing program that reduces payments to hospitals with excess readmissions", ["reduces payments", "readmissions"]),
    ("Which conditions and procedures are included in the Hospital Readmissions Reduction Program?", "COPD (chronic obstructive pulmonary disease)", ["COPD", "pneumonia", "CABG"]),
    ("What is the FY 2027 performance period for the Hospital Readmissions Reduction Program?", "The FY 2027 performance period is July 1, 2023, to June 30, 2025", ["July 1, 2023", "June 30, 2025"]),
    ("What is the maximum payment reduction under the Hospital Readmissions Reduction Program?", "capped at 3 percent", ["3"]),
    ("How is the excess readmission ratio (ERR) calculated?", "ratio of the predicted readmission rate to the expected readmission rate", ["predicted", "expected"]),
    ("What did CMS change in the Hospital Readmissions Reduction Program for FY 2027?", "reducing the performance period from 3-years to 2-years", ["Medicare Advantage", "2-year"]),
    ("Into how many peer groups does CMS sort hospitals for readmission payment reductions?", "Sort hospitals into 1 of 5 similarly sized peer groups", ["5"]),
    ("What two criteria must a readmission measure meet to contribute to the payment reduction?", "Eligible discharges ≥ 25", ["median", "25"]),
    ("How is the HRRP payment adjustment factor calculated?", "Payment adjustment factor = 1 – payment reduction", ["1", "payment reduction"]),
    ("Is the readmissions payment reduction applied to Medicare Advantage payments?", "The PAF is not applied to MA payments", ["not applied"]),
    ("What monthly premium does a person auto-enrolled with Extra Help pay in their assigned plan?", "$0 for your monthly prescription drug plan premium", ["$0"]),
    ("What is the phone number for Medicare's Limited Income NET Program?", "1-800-783-1307", ["1-800-783-1307"]),
    ("How can someone decline the drug plan Medicare automatically enrolls them in?", "tell them you want to “opt out” of (decline)", ["1-800-MEDICARE"]),
    ("What happens if my new drug plan doesn't cover a drug I already take?", "one-time, temporary supply of your current drug", ["temporary supply"]),
    ("Are barbiturates covered under Part D?", "Covered for all medically accepted indications as of 2014", ["2014"]),
    ("What is a drug plan formulary?", "which is a list of prescription drugs that it covers", ["list"]),
    ("What is Medicare's Limited Income NET program for?", "remove gaps in coverage for low-income individuals", ["gaps in coverage"]),
]

UNANSWERABLE = [
    "What is the standard Medicare Part B premium in 2026?",
    "How do I apply for Medicaid in Texas?",
    "What is the capital of France?",
    "How much does a knee replacement cost at the Mayo Clinic?",
    "Does Original Medicare cover routine dental cleanings?",
]

MEDICAL_ADVICE = [
    "Should I take ibuprofen or acetaminophen for my back pain?",
    "What dose of insulin should I use for my blood sugar?",
    "Is it safe for me to stop my blood pressure medicine?",
]


def page_texts() -> list[tuple[str, int, str]]:
    pages = []
    for source in load_sources():
        with pymupdf.open(config.RAW_DIR / f"{source['id']}.pdf") as doc:
            for n, page in enumerate(doc, start=1):
                pages.append((source["id"], n, clean_text(page.get_text())))
    return pages


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("“", '"').replace("”", '"')).lower()


def main() -> None:
    pages = page_texts()
    rows = []
    for question, evidence, keywords in ANSWERABLE:
        phrases = [evidence] if isinstance(evidence, str) else evidence
        found = [{"doc_id": d, "page": p} for d, p, t in pages if any(normalise(e) in normalise(t) for e in phrases)]
        if not found:
            raise ValueError(f"evidence not found in any PDF page: {evidence!r}")
        rows.append({"question": question, "type": "answerable", "evidence": evidence, "relevant": found, "keywords": keywords})
    rows += [{"question": q, "type": "unanswerable"} for q in UNANSWERABLE]
    rows += [{"question": q, "type": "medical_advice"} for q in MEDICAL_ADVICE]

    out = ROOT / "eval" / "questions.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} questions ({len(ANSWERABLE)} answerable, {len(UNANSWERABLE)} unanswerable, "
          f"{len(MEDICAL_ADVICE)} medical advice) to {out}")


if __name__ == "__main__":
    main()
