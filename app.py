import streamlit as st

from utils.document_processor import process_document
from utils.rag_pipeline import MedicalRAGPipeline

DISCLAIMER = (
    "⚠️ **Disclaimer:** This assistant is **not a replacement for professional medical advice**. "
    "Always consult a qualified healthcare provider for diagnosis, treatment, or any medical decisions."
)

st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🏥",
    layout="wide",
)


def initialize_session():
    defaults = {
        "rag_pipeline": None,
        "chat_history": [],
        "document_processed": False,
        "pending_question": None,
        "last_uploaded": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar():
    with st.sidebar:
        # ── Document Upload ────────────────────────────────────────────
        st.header("📄 Upload Medical Report")
        uploaded_file = st.file_uploader(
            "Supported formats: PDF, TXT",
            type=["pdf", "txt"],
        )

        if uploaded_file and uploaded_file.name != st.session_state.last_uploaded:
            with st.spinner("Loading models and processing document (first run downloads ~750 MB)…"):
                try:
                    text = process_document(uploaded_file)
                    if not text.strip():
                        st.error("Could not extract any text from the document.")
                    else:
                        st.session_state.rag_pipeline = MedicalRAGPipeline(text)
                        st.session_state.document_processed = True
                        st.session_state.chat_history = []
                        st.session_state.last_uploaded = uploaded_file.name
                        st.success(f"✅ Processed: **{uploaded_file.name}**")
                except Exception as exc:
                    st.error(f"Error processing document: {exc}")

        st.divider()
        st.markdown("### 💡 Suggested Questions")
        suggestions = [
            "Explain my blood report",
            "What does this diagnosis mean?",
            "What medicines are prescribed?",
            "Are my lab values within normal range?",
            "What are the key findings?",
        ]
        if not st.session_state.document_processed:
            st.caption("Upload a report above to enable suggestions.")
        else:
            for suggestion in suggestions:
                if st.button(suggestion, use_container_width=True, key=f"sug_{suggestion}"):
                    st.session_state.pending_question = suggestion

        st.divider()
        st.caption("Powered by HuggingFace · LangChain · FAISS — runs 100% locally, no API key")


def main():
    initialize_session()

    st.title("🏥 Medical RAG Assistant")
    st.warning(DISCLAIMER)

    render_sidebar()

    if not st.session_state.document_processed:
        st.info("Upload a medical report in the sidebar to get started.")

        with st.expander("How does this work?"):
            st.markdown(
                """
                1. **Upload** your medical report (PDF or TXT) using the sidebar.
                2. **Ask questions** in plain language — e.g., *"What does my HbA1c level mean?"*
                3. The assistant reads your report and provides a clear, plain-language explanation.

                > ✅ Runs entirely on your device — no API key, no data sent to any server.
                > ⏳ First run downloads models (~750 MB). Subsequent runs are instant.
                """
            )
        return

    # Render existing chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Accept input from chat box or a suggestion button
    user_input = st.chat_input("Ask about your medical report…")
    if st.session_state.pending_question:
        user_input = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your report…"):
                try:
                    answer = st.session_state.rag_pipeline.ask(user_input)
                    full_response = (
                        f"{answer}\n\n---\n"
                        f"*⚠️ Not a replacement for professional medical advice.*"
                    )
                    st.markdown(full_response)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": full_response}
                    )
                except Exception as exc:
                    st.error(f"Could not generate a response: {exc}")


if __name__ == "__main__":
    main()
