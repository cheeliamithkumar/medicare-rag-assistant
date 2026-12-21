"""Chat interface.

Run:  streamlit run app/ui.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="Medicare Policy Q&A", page_icon="💊")
st.title("Medicare Policy Q&A Assistant")
st.caption(
    "Answers come only from official CMS documents, with page citations. "
    "This is a demo project, not medical or legal advice."
)


@st.cache_resource(show_spinner="Loading documents and models...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


with st.sidebar:
    st.subheader("Settings")
    st.write(f"Retrieval: **{config.RETRIEVAL_MODE}**")
    st.write(f"LLM: **{config.LLM_BACKEND}**")
    st.subheader("Try asking")
    examples = [
        "How is the Part D late enrollment penalty calculated?",
        "Which conditions are in the Hospital Readmissions Reduction Program?",
        "Which part of Medicare covers flu shots?",
        "What drugs are excluded from Part D?",
    ]
    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about Medicare drug coverage or hospital readmissions") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            result = load_pipeline().ask(question)
        reply = result.answer
        cited = [s for s in result.sources if s["n"] in result.cited]
        if cited:
            reply += "\n\n**Sources**\n" + "\n".join(
                f"- [S{s['n']}] [{s['title']}, page {s['page']}]({s['url']})" for s in cited
            )
        st.markdown(reply)
        if result.sources and not result.refused:
            with st.expander("Retrieved passages"):
                for s in result.sources:
                    st.markdown(f"**[S{s['n']}] {s['title']}, page {s['page']}**")
                    st.caption(s["text"])
    st.session_state.messages.append({"role": "assistant", "content": reply})
