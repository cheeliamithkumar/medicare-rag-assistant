"""The full RAG pipeline: safety check -> retrieve -> generate -> check citations.

Use it from Python:
    from rag.pipeline import RAGPipeline
    print(RAGPipeline().ask("What drugs does Part D exclude?").answer)

Or from the command line:
    python -m rag.pipeline "What drugs does Part D exclude?"
"""
import re
import sys
from dataclasses import dataclass, field

from rag import config
from rag.grounding import attribute
from rag.llm import get_llm
from rag.prompts import NOT_FOUND
from rag.retriever import Retriever

MEDICAL_ADVICE_REFUSAL = (
    "I can explain Medicare coverage rules, but I can't give personal medical advice such as which drug "
    "or dose to take. Please ask your doctor or pharmacist. For coverage questions, you can call "
    "1-800-MEDICARE (1-800-633-4227)."
)

# Questions asking for personal medical decisions, not Medicare rules.
MEDICAL_ADVICE_PATTERNS = [
    r"\bshould i (take|stop|start|switch|use)\b",
    r"\bhow (much|many) .* (should|can) i take\b",
    r"\b(dose|dosage|mg)\b.*\b(i|me|my)\b",
    r"\b(diagnose|diagnosis)\b.*\b(me|my)\b",
    r"\bis it safe (for me|to take)\b",
    r"\bwhat (medicine|medication|drug) should i\b",
]


def is_medical_advice(question: str) -> bool:
    q = question.lower()
    return any(re.search(p, q) for p in MEDICAL_ADVICE_PATTERNS)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)  # source numbers the answer actually cites
    refused: bool = False  # declined as medical advice
    not_found: bool = False  # the documents don't answer it
    grounded: bool = True  # every factual answer carries at least one valid citation
    support: float = 1.0  # share of answer sentences backed by a source


def check_citations(text: str, n_sources: int) -> tuple[str, list[int], bool]:
    """Remove citations to sources that don't exist and report which ones are valid."""
    cited = []
    # Small models sometimes write (S1), [Source 1] or [S1, S2]; turn those into [S1][S2] first.
    text = re.sub(r"[\[(]\s*(?:S|Source)\s*(\d+)\s*[\])]", r"[S\1]", text)
    text = re.sub(r"\[S(\d+)((?:\s*,\s*S?\d+)+)\]",
                  lambda m: "".join(f"[S{n}]" for n in [m.group(1)] + re.findall(r"\d+", m.group(2))), text)

    def keep(match):
        n = int(match.group(1))
        if 1 <= n <= n_sources:
            cited.append(n)
            return match.group(0)
        return ""

    cleaned = re.sub(r"\[S(\d+)\]", keep, text)
    return cleaned.strip(), sorted(set(cited)), bool(cited)


class RAGPipeline:
    def __init__(self, retriever: Retriever | None = None, llm=None, top_k: int = config.TOP_K,
                 min_relevance: float = config.MIN_RELEVANCE, min_supported: float = config.MIN_SUPPORTED):
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm()
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.min_supported = min_supported

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if is_medical_advice(question):
            return Answer(question, MEDICAL_ADVICE_REFUSAL, refused=True)

        hits = self.retriever.search(question, self.top_k)
        sources = [
            {"n": n, "title": h.chunk.title, "page": h.chunk.page, "url": f"{h.chunk.url}#page={h.chunk.page}",
             "doc_id": h.chunk.doc_id, "text": h.chunk.text}
            for n, h in enumerate(hits, start=1)
        ]
        if not hits:
            return Answer(question, NOT_FOUND, not_found=True)
        # Dense scores are cosine similarities; a weak best match means the documents don't cover the topic.
        if self.retriever.mode == "dense" and hits[0].score < self.min_relevance:
            return Answer(question, NOT_FOUND, sources=sources, not_found=True)

        raw = self.llm.generate(question, hits)
        if NOT_FOUND.lower().rstrip(".") in raw.lower():
            return Answer(question, NOT_FOUND, sources=sources, not_found=True)

        text, _, _ = check_citations(raw, len(hits))
        text, cited, supported = attribute(text, [h.chunk.text for h in hits])
        if supported < self.min_supported:
            # Most of the answer isn't in the sources, so it likely came from the model's memory.
            return Answer(question, NOT_FOUND, sources=sources, not_found=True, support=supported)
        grounded = bool(cited)
        if supported < 1.0:
            text += "\n\n(Note: part of this answer could not be matched to a source, so check it.)"
        return Answer(question, text, sources=sources, cited=cited, grounded=grounded, support=supported)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What drugs are excluded from Medicare Part D?"
    result = RAGPipeline().ask(question)
    print(result.answer, "\n")
    for s in result.sources:
        marker = "*" if s["n"] in result.cited else " "
        print(f"{marker} [S{s['n']}] {s['title']}, page {s['page']}")
