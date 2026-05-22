"""
Document Processor: Extract text from PDFs and chunk intelligently.
"""
import re
from typing import List, Dict
from PyPDF2 import PdfReader
import streamlit as st

class DocumentProcessor:
    """Handles PDF text extraction and semantic chunking."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text(self, pdf_file) -> str:
        """Extract raw text from uploaded PDF."""
        try:
            pdf_reader = PdfReader(pdf_file)
            text = ""
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            return text.strip()
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            return ""

    def clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special artifacts
        text = re.sub(r'[^\w\s.,;:!?()-]', '', text)
        return text.strip()

    def chunk_text(self, text: str, source_name: str) -> List[Dict]:
        """
        Split text into overlapping chunks with metadata.
        Returns list of dicts: {text, source, chunk_index, page_hint}
        """
        text = self.clean_text(text)

        # Split by sentences first (better than fixed length)
        sentences = re.split(r'(?<=[.!?])\s+', text)

        chunks = []
        current_chunk = []
        current_length = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            # If adding this sentence exceeds chunk size, save current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append({
                    "text": chunk_text,
                    "source": source_name,
                    "chunk_index": chunk_index,
                    "char_count": len(chunk_text)
                })

                # Overlap: keep last few sentences for context
                overlap_text = " ".join(current_chunk[-2:]) if len(current_chunk) >= 2 else current_chunk[-1]
                current_chunk = overlap_text.split(". ") if ". " in overlap_text else [overlap_text]
                current_length = sum(len(s) for s in current_chunk)
                chunk_index += 1

            current_chunk.append(sentence)
            current_length += sentence_length

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append({
                "text": chunk_text,
                "source": source_name,
                "chunk_index": chunk_index,
                "char_count": len(chunk_text)
            })

        return chunks

    def process_pdf(self, pdf_file, filename: str) -> List[Dict]:
        """Full pipeline: PDF → text → chunks."""
        raw_text = self.extract_text(pdf_file)
        if not raw_text:
            return []
        return self.chunk_text(raw_text, filename)
