import os
import tempfile
import streamlit as st
from rag_core import build_index, answer

st.set_page_config(page_title="PDF RAG", page_icon="📄")
st.title("📄 PDF Question Answering")

api_key = os.environ.get("OPENAI_API_KEY", "")
if not api_key:
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        import rag_core
        from openai import OpenAI
        rag_core.client = OpenAI(api_key=api_key)

st.divider()

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded and st.button("Process PDF"):
    with st.spinner("Extracting and indexing..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        n = build_index(tmp_path)
        os.unlink(tmp_path)
        st.session_state["ready"] = True
    st.success(f"Done — {n} chunks indexed.")

st.divider()

if st.session_state.get("ready"):
    question = st.text_input("Ask a question about the document")
    if st.button("Get Answer") and question.strip():
        with st.spinner("Thinking..."):
            result = answer(question.strip())

        st.markdown("**Answer:**")
        st.write(result["answer"])

        st.subheader("Run Metrics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Time Taken (s)", f"{result['elapsed_seconds']:.2f}")
        c2.metric("Total Tokens", str(result["total_tokens"]))
        c3.metric(
            "Estimated Cost (USD)", f"${result['estimated_cost_usd']:.6f}"
        )
        c4.metric(
            "Estimated Cost (INR)", f"₹{result['estimated_cost_inr']:.2f}"
        )
else:
    st.info("Upload and process a PDF to start asking questions.")
