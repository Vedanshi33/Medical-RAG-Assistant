# 🏥 Medical RAG Assistant

A fully **local** Retrieval-Augmented Generation (RAG) chatbot that lets users upload medical reports and ask plain-language questions about them.

> ⚠️ **Not a replacement for professional medical advice.** Always consult a qualified healthcare provider.

---

## Features

- Upload medical reports as **PDF** or **TXT**
- Ask questions like:
  - *"Explain my blood report."*
  - *"What does this diagnosis mean?"*
  - *"What medicines are prescribed?"*
  - *"Are my lab values within normal range?"*
- Answers are grounded exclusively in the uploaded document
- Persistent disclaimer on every response
- ✅ **100% local — no API key, no internet required after first run**

---

## Requirements

- Python 3.9 or higher
- ~750 MB disk space (models downloaded once on first run)

---

## Setup (any system)

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd medical
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

> ⏳ **First run only:** two models are downloaded automatically (~750 MB total).  
> Every run after that starts instantly from cache.

---

## Project Structure

```
medical/
├── app.py                      # Streamlit UI
├── requirements.txt            # All dependencies
├── README.md
└── utils/
    ├── __init__.py
    ├── document_processor.py   # PDF / TXT text extraction
    └── rag_pipeline.py         # Local RAG pipeline (HuggingFace + FAISS)
```

---

## Models Used (both free, auto-downloaded)

| Model | Size | Purpose |
|-------|------|---------|
| `sentence-transformers/all-MiniLM-L6-v2` | ~90 MB | Embed report text for search |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | ~650 MB | Generate plain-language answers |

---

## How It Works

```
Upload report (PDF/TXT)
       │
       ▼
Text extraction (pdfplumber)
       │
       ▼
Chunk & embed text (MiniLM → FAISS)
       │
       ▼
User asks a question
       │
       ▼
Retrieve top-3 relevant chunks
       │
       ▼
TinyLlama generates a plain-language answer
       │
       ▼
Response displayed with medical disclaimer
```

---

## Privacy

- Everything runs **on your device** — no data is sent to any external server.
- The vector index lives in memory only and is cleared when a new document is uploaded.
- Models are cached locally by HuggingFace in `~/.cache/huggingface/`.
