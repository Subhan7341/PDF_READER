"""
Vector Store: Simple in-memory vector search using scikit-learn (no ChromaDB needed).
"""
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict
import streamlit as st
from config import Config

class VectorStore:
    """Simple vector store using numpy + scikit-learn."""

    def __init__(self):
        with st.spinner("Loading embedding model... (one-time, ~80MB)"):
            self.embedder = SentenceTransformer(Config.EMBEDDING_MODEL)

        self.documents = []  # List of dicts: {text, source, chunk_index}
        self.embeddings = None  # numpy array of shape (n_docs, embedding_dim)

    def add_documents(self, chunks: List[Dict]) -> int:
        """Embed and store document chunks."""
        if not chunks:
            st.warning("No chunks to add!")
            return 0

        texts = [chunk["text"] for chunk in chunks]

        try:
            new_embeddings = self.embedder.encode(texts, show_progress_bar=False)

            # Ensure it's 2D numpy array
            if len(new_embeddings.shape) == 1:
                new_embeddings = new_embeddings.reshape(1, -1)

            # Store documents
            for chunk in chunks:
                self.documents.append({
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"]
                })

            # Store embeddings
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])

            st.success(f"Added {len(chunks)} chunks. Total: {len(self.documents)}")
            return len(chunks)

        except Exception as e:
            st.error(f"Error embedding chunks: {e}")
            return 0

    def query(self, question: str, top_k: int = None) -> List[Dict]:
        """Retrieve most relevant chunks for a question."""
        top_k = top_k or Config.TOP_K

        if not self.documents or self.embeddings is None:
            st.warning("No documents in vector store!")
            return []

        # Embed the question
        query_embedding = self.embedder.encode([question])

        # Ensure 2D
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Compute cosine similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # Filter by threshold
        retrieved = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score < Config.SIMILARITY_THRESHOLD:
                continue
            doc = self.documents[idx]
            retrieved.append({
                "text": doc["text"],
                "source": doc["source"],
                "chunk_index": doc["chunk_index"],
                "relevance_score": round(score, 3)
            })

        if not retrieved:
            st.info(f"Found {len(top_indices)} chunks but all below threshold {Config.SIMILARITY_THRESHOLD}")

        return retrieved

    def get_stats(self) -> Dict:
        """Get collection statistics."""
        return {"total_documents": len(self.documents)}

    def clear(self):
        """Clear all documents."""
        self.documents = []
        self.embeddings = None
