from __future__ import annotations

# torch and transformers are imported lazily inside __init__ to keep Streamlit startup fast

_TEMPLATE = """\
<|system|>
You are a helpful and empathetic medical information assistant. Help patients \
understand their medical reports, lab results, diagnoses, and prescribed medications.
- Explain medical terms in clear, plain language.
- Highlight key findings, values, and concerns.
- Provide reference ranges for lab values where relevant.
- If information is not in the report, clearly say so.
- Always remind the user to consult a qualified healthcare provider.
</s>
<|user|>
Report context:
{context}

Question: {question}
</s>
<|assistant|>"""


def _format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


class MedicalRAGPipeline:
    """Fully local RAG pipeline — no API key required."""

    def __init__(self, document_text: str) -> None:
        # Deferred heavy imports so the Streamlit UI loads instantly
        import torch
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.llms import HuggingFacePipeline
        from langchain_community.vectorstores import FAISS
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from transformers import pipeline as hf_pipeline

        prompt = PromptTemplate(template=_TEMPLATE, input_variables=["context", "question"])
        device = "cuda" if torch.cuda.is_available() else "cpu"

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
        chunks = splitter.split_text(document_text)
        vector_store = FAISS.from_texts(chunks, embeddings)
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})

        pipe = hf_pipeline(
            "text-generation",
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            max_new_tokens=400,
            temperature=0.3,
            do_sample=True,
            return_full_text=False,
            device=0 if device == "cuda" else -1,
        )
        llm = HuggingFacePipeline(pipeline=pipe)

        self._chain = (
            {"context": retriever | _format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    def ask(self, question: str) -> str:
        return self._chain.invoke(question).strip()
