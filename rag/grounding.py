"""Checks that an answer is backed by the retrieved sources, without trusting the LLM to do it.

Small LLMs often skip citations or answer from memory. So after generation:
1. each answer sentence is matched to the source that shares the most content words, and cited;
2. a sentence counts as supported only if at least half its content words, and every number in it, appear in
   that source;
3. if most sentences are unsupported, the answer is treated as "not found" instead of being shown.
"""
import re

from rag.retriever import tokenize

NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in tokenize(text) if not w.isdigit()}


def _numbers(text: str) -> set[str]:
    return {n.strip("$%.,").replace(",", "") for n in NUMBER.findall(text)} - {""}


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*•\t") for p in parts if len(_words(p)) >= 3]


def support(sentence: str, source_text: str) -> float:
    """Share of the sentence's content words found in the source (0 if any number is missing from it)."""
    words = _words(re.sub(r"\[S\d+\]", "", sentence))
    if not words:
        return 0.0
    if not _numbers(re.sub(r"\[S\d+\]", "", sentence)) <= _numbers(source_text):
        return 0.0
    return len(words & _words(source_text)) / len(words)


def attribute(answer: str, sources: list[str], min_support: float = 0.5) -> tuple[str, list[int], float]:
    """Add a [Sn] citation to each supported sentence that lacks one.

    Returns the answer with citations, the cited source numbers, and the share of supported sentences.
    """
    sentences = split_sentences(answer)
    if not sentences:
        return answer, [], 0.0
    cited, supported = set(), 0
    for sentence in sentences:
        scores = [support(sentence, s) for s in sources]
        best = max(range(len(sources)), key=lambda i: scores[i]) if sources else None
        if best is None or scores[best] < min_support:
            continue
        supported += 1
        cited.add(best + 1)
        if not re.search(r"\[S\d+\]", sentence):
            answer = answer.replace(sentence, f"{sentence.rstrip()} [S{best + 1}]", 1)
    answer = re.sub(r"(\[S\d+\])(\s*\1)+", r"\1", answer)  # "[S1] [S1]" -> "[S1]"
    return answer, sorted(cited), supported / len(sentences)
