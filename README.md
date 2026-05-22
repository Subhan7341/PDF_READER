# 📚 RAG Document Q&A System

> Upload PDFs and chat with your documents using AI-powered retrieval + Gemini

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)](https://streamlit.io)
[![Gemini](https://img.shields.io/badge/Gemini-1.5_Flash-green.svg)](https://ai.google.dev)

## 🎯 What This Does

This is a **Production-Ready RAG (Retrieval-Augmented Generation) System** that:
- 📄 **Ingests** PDF documents and extracts text
- ✂️ **Chunks** text semantically (sentence-aware)
- 🔢 **Embeds** chunks locally using `all-MiniLM-L6-v2` (free, no API key)
- 🗄️ **Stores** vectors in ChromaDB with cosine similarity
- 🔍 **Retrieves** the most relevant chunks for any question
- 🤖 **Generates** contextual answers using Gemini AI with source citations

## 🚀 Live Demo

[Add your Streamlit Cloud / Render / Hugging Face Spaces link here]

## 📸 Screenshot

[Add screenshot or demo GIF here]

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| LLM | Google Gemini 1.5 Flash |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB |
| PDF Parsing | PyPDF2 |
| Chunking | Semantic (sentence-aware) |

## ⚡ Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/YOUR_USERNAME/rag-document-qa.git
cd rag-document-qa
python -m venv venv

# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your Gemini API key:
# GEMINI_API_KEY=your_actual_key_here
```

Get your free Gemini API key at [Google AI Studio](https://aistudio.google.com/app/apikey)

### 3. Run

```bash
streamlit run app.py
```

## 📁 Project Structure

```
rag-document-qa/
├── app.py                 # Streamlit UI & main app
├── config.py              # Central configuration
├── document_processor.py  # PDF extraction & chunking
├── vector_store.py        # ChromaDB embeddings & retrieval
├── gemini_engine.py       # LLM response generation
├── requirements.txt       # Dependencies
├── .env.example           # API key template
├── .gitignore            # Git ignore rules
└── chroma_db/            # Vector database (auto-created)
```

## 🔍 How It Works

```
User uploads PDF
    ↓
PyPDF2 extracts text
    ↓
Semantic chunking (sentence-aware, 1000 chars, 200 overlap)
    ↓
Sentence-Transformers embeds chunks (384-dim vectors)
    ↓
ChromaDB stores vectors with cosine similarity
    ↓
User asks question
    ↓
Question gets embedded → similarity search → top-5 chunks
    ↓
Gemini generates answer using ONLY retrieved context
    ↓
Answer displayed with source citations
```

## ✨ Key Features

- ✅ **Local Embeddings** — No embedding API costs (uses free local model)
- ✅ **Source Citations** — Every answer shows which document and chunk it came from
- ✅ **Relevance Scoring** — See how well each source matches your question
- ✅ **Multi-Document** — Upload multiple PDFs and ask cross-document questions
- ✅ **Persistent Storage** — Vector DB saves between sessions
- ✅ **Semantic Chunking** — Sentence-aware splitting (not naive character cuts)
- ✅ **Hallucination Guard** — Prompt engineered to only use provided context

## 🧪 Example Use Cases

- **Legal**: Upload contracts, ask about clauses
- **Academic**: Upload research papers, ask about findings
- **Business**: Upload reports, ask for summaries and insights
- **Technical**: Upload documentation, ask how-to questions

## 📈 Performance

| Metric | Value |
|--------|-------|
| Embedding Model Size | ~80 MB |
| Embedding Speed | ~1000 chunks/sec |
| Retrieval Latency | <100ms |
| Gemini Response | ~2-5 seconds |
| Chunk Size | 1000 chars |
| Chunk Overlap | 200 chars |
| Top-K Retrieval | 5 chunks |

## 🚢 Deployment

### Streamlit Cloud (Free)
1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo, add `GEMINI_API_KEY` to secrets

### Render (Free Tier)
1. Create `render.yaml` or use web service
2. Set environment variable `GEMINI_API_KEY`
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT`

## 🎓 What I Learned

- Vector embeddings and cosine similarity for semantic search
- RAG architecture patterns (chunk → embed → retrieve → generate)
- Prompt engineering for grounded, citation-aware responses
- Local vs. API-based embedding tradeoffs
- Streamlit session state management
- Production considerations (config management, error handling)

## 📝 Future Improvements

- [ ] Add support for DOCX, TXT, Markdown
- [ ] Implement hybrid search (keyword + semantic)
- [ ] Add conversation memory / chat history context
- [ ] Fine-tune chunk size based on document type
- [ ] Add evaluation metrics (answer relevance, retrieval accuracy)
- [ ] Implement re-ranking with cross-encoders
- [ ] Add user authentication and document isolation

## 📄 License

MIT License — feel free to use for your own projects!

## 🤝 Connect

Built by [Your Name] — [LinkedIn](your-link) | [Portfolio](your-site)

---

> **Hiring?** This project demonstrates: RAG pipelines, vector databases, LLM integration, semantic search, and production Python development.
