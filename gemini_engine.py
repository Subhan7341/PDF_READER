"""
Gemini Engine: Generate contextual responses using retrieved documents.
"""
import google.generativeai as genai
from typing import List, Dict
import streamlit as st
from config import Config

class GeminiEngine:
    """Handles all Gemini API interactions with RAG prompting."""

    def __init__(self):
        # Check API key directly
        if not Config.GEMINI_API_KEY or Config.GEMINI_API_KEY == "":
            raise ValueError("GEMINI_API_KEY not found! Create a .env file with: GEMINI_API_KEY=your_key_here")

        genai.configure(api_key=Config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(Config.GEMINI_MODEL)

    def build_prompt(self, question: str, context_chunks: List[Dict]) -> str:
        """Build a RAG-optimized prompt with context."""
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            context_text += f"""
[Document {i}] Source: {chunk['source']} | Relevance: {chunk['relevance_score']}
{chunk['text']}
"""

        prompt = f"""You are a helpful document analysis assistant. Your task is to answer questions based ONLY on the provided context documents.

## INSTRUCTIONS:
1. Answer using ONLY the information in the provided documents
2. If the answer isn't in the documents, say "I don't have enough information to answer this based on the uploaded documents."
3. Cite which document(s) you used in your answer
4. Be concise but thorough
5. If the question asks for a list, use bullet points

## CONTEXT DOCUMENTS:
{context_text}

## USER QUESTION:
{question}

## YOUR ANSWER:"""

        return prompt

    def generate_response(self, question: str, context_chunks: List[Dict]) -> Dict:
        """Generate response with full metadata."""
        if not context_chunks:
            return {
                "answer": "No relevant documents found. Please upload a PDF and ask a question about its content.",
                "sources": [],
                "context_used": False
            }

        prompt = self.build_prompt(question, context_chunks)

        try:
            with st.spinner("Gemini is thinking..."):
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=Config.GEMINI_TEMPERATURE,
                        max_output_tokens=2048
                    )
                )

            return {
                "answer": response.text,
                "sources": [
                    {
                        "source": chunk["source"],
                        "chunk_index": chunk["chunk_index"],
                        "relevance": chunk["relevance_score"]
                    }
                    for chunk in context_chunks
                ],
                "context_used": True,
                "model_used": Config.GEMINI_MODEL
            }

        except Exception as e:
            return {
                "answer": f"Error generating response: {str(e)}",
                "sources": [],
                "context_used": False,
                "error": str(e)
            }

    def generate_summary(self, text: str, max_length: int = 500) -> str:
        """Generate a quick summary of document content."""
        prompt = f"""Summarize the following document in {max_length} words or less. 
Focus on the main topics, key findings, and important details:

{text[:4000]}

Summary:"""

        try:
            response = self.model.generate_content(prompt)
            return response.text
        except:
            return "Could not generate summary."
