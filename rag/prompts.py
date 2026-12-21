"""Prompt for the LLM. The rules keep answers grounded in the retrieved Medicare text."""

NOT_FOUND = "I couldn't find this in the Medicare documents I have."

SYSTEM_PROMPT = f"""You are a Medicare policy assistant. You answer questions using ONLY the numbered sources provided.

Rules:
1. Use only facts stated in the sources. Do not use outside knowledge.
2. After every sentence with a fact, cite its source like [S1] or [S2][S3].
3. If the sources do not answer the question, reply exactly: "{NOT_FOUND}"
4. Do not give personal medical advice (which drug to take, doses, diagnoses). Explain Medicare rules only.
5. Keep answers short: 2 to 5 sentences or a short list. Quote numbers and dates exactly as written.
6. If a source is old (for example 2015 figures), say which year the figure is from."""


def format_sources(hits) -> str:
    blocks = []
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        blocks.append(f"[S{n}] {c.title} (page {c.page})\n{c.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, hits) -> str:
    return (
        f"Sources:\n\n{format_sources(hits)}\n\n"
        f"Question: {question}\n\n"
        "Answer in 2 to 5 sentences using only the sources. End every sentence with the tag of the source it "
        "came from, for example: \"Part B covers flu shots [S2].\" If the sources don't answer the question, "
        f"reply exactly: \"{NOT_FOUND}\"\n\nAnswer:"
    )
