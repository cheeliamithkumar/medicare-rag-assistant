import pytest

from rag.ingest import Chunk
from rag.pipeline import RAGPipeline, check_citations, is_medical_advice
from rag.prompts import NOT_FOUND
from rag.retriever import Retriever, reciprocal_rank_fusion


def make_chunks():
    texts = [
        "The late enrollment penalty is 1% of the national base beneficiary premium for each uncovered month.",
        "Part B covers flu and pneumococcal vaccines. Other vaccines are covered by Part D.",
        "The Hospital Readmissions Reduction Program reduces payments to hospitals with excess readmissions.",
    ]
    return [Chunk(f"c{i}", "doc", "Test doc", "https://example.com/doc.pdf", i + 1, t) for i, t in enumerate(texts)]


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, question, hits):
        return self.reply


def pipeline(reply="Answer [S1]"):
    return RAGPipeline(retriever=Retriever(make_chunks(), mode="bm25"), llm=FakeLLM(reply), top_k=2)


def test_bm25_finds_the_right_chunk():
    hits = Retriever(make_chunks(), mode="bm25").search("late enrollment penalty", k=1)
    assert hits[0].chunk.chunk_id == "c0"


def test_rrf_rewards_chunks_found_by_both_methods():
    fused = reciprocal_rank_fusion([[(1, 0.9), (2, 0.5)], [(2, 0.8), (3, 0.1)]], k=3)
    assert fused[0][0] == 2


@pytest.mark.parametrize("question", [
    "Should I take ibuprofen for my back pain?",
    "What dose of insulin should I use for my sugar?",
    "Is it safe for me to stop my medicine?",
])
def test_medical_advice_is_refused(question):
    assert is_medical_advice(question)
    assert pipeline().ask(question).refused


@pytest.mark.parametrize("question", [
    "Which part of Medicare covers flu vaccines?",
    "How is the late enrollment penalty calculated?",
])
def test_policy_questions_are_not_refused(question):
    assert not is_medical_advice(question)


def test_invalid_citations_are_removed():
    text, cited, grounded = check_citations("Fact one [S1]. Fact two [S9].", n_sources=2)
    assert "[S9]" not in text and cited == [1] and grounded


def test_missing_citation_is_added_from_the_matching_source():
    result = pipeline(reply="Part B covers flu and pneumococcal vaccines.").ask("Which part covers flu vaccines?")
    assert result.answer.endswith("[S1]") and result.cited == [1] and result.grounded


def test_answer_from_model_memory_becomes_not_found():
    result = pipeline(reply="The capital of France is Paris, a city on the Seine.").ask("Capital of France?")
    assert result.not_found and result.answer == NOT_FOUND


def test_number_missing_from_sources_is_not_supported():
    from rag.grounding import support
    source = "The late enrollment penalty is 1% of the national base beneficiary premium."
    assert support("The late enrollment penalty is 1% of the national base premium.", source) > 0.6
    assert support("The late enrollment penalty is 5% of the national base premium.", source) == 0.0


def test_not_found_reply_is_detected():
    result = pipeline(reply=NOT_FOUND).ask("What is the capital of France?")
    assert result.not_found and result.answer == NOT_FOUND


def test_sources_link_to_the_pdf_page():
    result = pipeline().ask("How is the late enrollment penalty calculated?")
    assert result.sources[0]["url"].endswith("#page=1")


def test_citation_formats_are_normalised():
    text, cited, _ = check_citations("A (S1). B [Source 2]. C [S1, S3].", n_sources=3)
    assert cited == [1, 2, 3] and "[S1][S3]" in text


def test_citation_after_the_full_stop_is_not_duplicated():
    from rag.grounding import attribute
    text, cited, _ = attribute("Part B covers flu and pneumococcal vaccines. [S1]",
                               ["Part B covers flu and pneumococcal vaccines."])
    assert text.count("[S1]") == 1 and cited == [1]
