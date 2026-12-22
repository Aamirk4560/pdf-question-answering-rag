import io

import streamlit as st
from pypdf.errors import PyPdfError

from llm import LLMError
from rag import DocumentIndex, read_pdf

st.set_page_config(page_title="PDF Question Answering", page_icon="📄")
st.title("📄 PDF Question Answering")
st.write("Upload a PDF and ask questions about it. Answers come with the pages they are based on.")


@st.cache_resource(max_entries=5, show_spinner="Reading the PDF...")
def build_index(content: bytes) -> DocumentIndex:
    return DocumentIndex(read_pdf(io.BytesIO(content)))


uploaded = st.file_uploader("PDF file", type="pdf")
if uploaded is None:
    st.stop()

try:
    index = build_index(uploaded.getvalue())
except (PyPdfError, ValueError) as error:
    st.error(f"This PDF could not be used. {error}")
    st.stop()
st.success(f"{uploaded.name} is ready ({len(index.chunks)} text sections).")

with st.form("question"):
    question = st.text_input("Question")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    try:
        with st.spinner("Searching the document..."):
            answer, sources = index.answer(question)
    except LLMError as error:
        st.error(str(error))
    else:
        st.markdown(answer)
        with st.expander("Text used for this answer"):
            for chunk in sources:
                st.markdown(f"**Page {chunk.page}**")
                st.text(chunk.text)
