"""
RAG Document Q&A System - Streamlit App
Upload PDFs → Ask Questions → Get AI Answers with Sources
"""
import streamlit as st
import os

# MUST be first Streamlit command
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1f77b4; }
    .source-badge { background-color: #e8f4f8; border-left: 4px solid #1f77b4; 
                    padding: 8px 12px; margin: 4px 0; border-radius: 4px; font-size: 0.9rem; }
    .chat-user { background-color: #e3f2fd; padding: 12px; 
                 border-radius: 12px 12px 0 12px; margin: 8px 0; }
    .chat-assistant { background-color: #f5f5f5; padding: 12px; 
                      border-radius: 12px 12px 12px 0; margin: 8px 0; 
                      border-left: 4px solid #4caf50; }
    .error-box { background-color: #ffebee; border-left: 4px solid #f44336; 
                 padding: 12px; margin: 8px 0; border-radius: 4px; }
    .success-box { background-color: #e8f5e9; border-left: 4px solid #4caf50; 
                   padding: 12px; margin: 8px 0; border-radius: 4px; }
    .info-box { background-color: #e3f2fd; border-left: 4px solid #2196f3; 
                 padding: 12px; margin: 8px 0; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "system_ready" not in st.session_state:
    st.session_state.system_ready = False
if "init_error" not in st.session_state:
    st.session_state.init_error = None

# Header
st.markdown('<div class="main-header">📚 RAG Document Q&A</div>', unsafe_allow_html=True)
st.markdown("Upload PDFs, then ask questions about their content. Powered by Gemini + Vector Search.")
st.divider()

# Initialize system with error handling
@st.cache_resource
def init_system():
    """Initialize all components with error handling."""
    try:
        from config import Config
        from document_processor import DocumentProcessor
        from vector_store import VectorStore
        from gemini_engine import GeminiEngine

        # Check API key
        if not Config.GEMINI_API_KEY or Config.GEMINI_API_KEY == "":
            return None, "GEMINI_API_KEY not found! Create a .env file with: GEMINI_API_KEY=your_key_here"

        processor = DocumentProcessor(chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP)
        vector_store = VectorStore()
        gemini = GeminiEngine()

        return {"processor": processor, "vector_store": vector_store, "gemini": gemini}, None
    except Exception as e:
        return None, f"System initialization failed: {str(e)}. Try: pip install -r requirements.txt"

# Lazy initialization
if not st.session_state.system_ready and st.session_state.init_error is None:
    with st.spinner("Initializing system..."):
        system, error = init_system()

    if error:
        st.session_state.init_error = error
    else:
        st.session_state.processor = system["processor"]
        st.session_state.vector_store = system["vector_store"]
        st.session_state.gemini = system["gemini"]
        st.session_state.system_ready = True

# Show initialization error if any
if st.session_state.init_error:
    st.markdown(f'<div class="error-box">{st.session_state.init_error}</div>', unsafe_allow_html=True)
    st.stop()

# Sidebar
with st.sidebar:
    st.header("Document Upload")
    st.markdown('<div class="info-box">Upload PDFs to build your knowledge base</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF documents"
    )

    if uploaded_files and st.button("Process Documents", type="primary"):
        total_chunks = 0
        progress_bar = st.progress(0)

        for idx, uploaded_file in enumerate(uploaded_files):
            if uploaded_file.name in st.session_state.uploaded_files:
                st.info(f"{uploaded_file.name} already processed")
                continue

            try:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    chunks = st.session_state.processor.process_pdf(uploaded_file, uploaded_file.name)

                if chunks:
                    st.write(f"Extracted {len(chunks)} chunks from {uploaded_file.name}")
                    added = st.session_state.vector_store.add_documents(chunks)
                    total_chunks += added
                    st.session_state.uploaded_files.append(uploaded_file.name)
                    st.markdown(f'<div class="success-box">{uploaded_file.name}: {added} chunks indexed</div>', unsafe_allow_html=True)
                else:
                    st.warning(f"{uploaded_file.name}: No text extracted")
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")

            progress_bar.progress((idx + 1) / len(uploaded_files))

        progress_bar.empty()
        if total_chunks > 0:
            st.balloons()
            st.success(f"Total chunks indexed: {total_chunks}")

    st.divider()
    st.header("Stats")
    try:
        stats = st.session_state.vector_store.get_stats()
        st.metric("Indexed Chunks", stats.get("total_documents", 0))
    except:
        st.metric("Indexed Chunks", 0)
    st.metric("Uploaded Files", len(st.session_state.uploaded_files))

    if st.session_state.uploaded_files:
        st.subheader("Files")
        for f in st.session_state.uploaded_files:
            st.caption(f"- {f}")

    st.divider()
    if st.button("Clear All Data", type="secondary"):
        try:
            st.session_state.vector_store.clear()
        except:
            pass
        st.session_state.messages = []
        st.session_state.uploaded_files = []
        st.rerun()

    st.divider()
    st.caption("Built with Streamlit + scikit-learn + Gemini")

# Main chat area
col1, col2 = st.columns([3, 1])

with col1:
    try:
        stats = st.session_state.vector_store.get_stats()
        doc_count = stats.get("total_documents", 0)
    except:
        doc_count = 0

    if doc_count == 0:
        st.markdown("""
        <div class="info-box">
            <h3>Welcome! Get started in 3 steps:</h3>
            <ol>
                <li><b>Upload a PDF</b> in the sidebar on the left</li>
                <li>Click <b>"Process Documents"</b></li>
                <li><b>Ask questions</b> about the document content here</li>
            </ol>
            <p><b>Example questions:</b> "What is this about?", "Summarize the main points"</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        question = st.chat_input("Ask a question about your documents...")

        if question:
            st.session_state.messages.append({"role": "user", "content": question})

            try:
                with st.spinner("Searching documents..."):
                    retrieved = st.session_state.vector_store.query(question)

                if not retrieved:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "No relevant documents found. The PDF might have no extractable text, or the question doesn't match the content. Try asking something related to the document."
                    })
                else:
                    result = st.session_state.gemini.generate_response(question, retrieved)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result.get("answer", "No answer generated"),
                        "sources": result.get("sources", [])
                    })
            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {str(e)}"
                })

            st.rerun()

    # Display chat history
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="chat-user">You: {message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-assistant">Assistant: {message["content"]}</div>', unsafe_allow_html=True)

            if message.get("sources"):
                with st.expander("View Sources"):
                    for src in message["sources"]:
                        source_name = src.get("source", "Unknown")
                        chunk_idx = src.get("chunk_index", "?")
                        relevance = src.get("relevance", 0)
                        st.markdown(
                            f'<div class="source-badge"><b>{source_name}</b> | Chunk #{chunk_idx} | Relevance: {relevance:.2f}</div>',
                            unsafe_allow_html=True
                        )

with col2:
    st.header("Tips")
    st.markdown("""
    - Ask specific questions
    - Use quotes for exact phrases
    - Upload multiple docs for cross-insights
    - Wait for "chunks indexed" before asking
    """)

    st.header("How it works")
    st.markdown("""
    1. Upload PDFs
    2. Chunk into semantic pieces
    3. Embed using local AI model
    4. Store in vector database
    5. Retrieve relevant chunks
    6. Generate answer with Gemini
    """)

    st.header("Need Help?")
    st.markdown("""
    If you see errors:
    - Check your .env file has GEMINI_API_KEY
    - Run: pip install -r requirements.txt
    - Check terminal for red error messages
    """)
