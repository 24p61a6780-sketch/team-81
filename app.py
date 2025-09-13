import streamlit as st

st.title("Studymate AI Learning Assistant")

st.write("Upload your study material (PDF) and ask questions!")
import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    st.write("Extracted Text Preview:")
    st.write(text[:500])  # Shows the first 500 characters

from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load the model for embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Function to split text into reasonable size chunks for semantic search
def chunk_text(text, size=500):
    words = text.split()
    chunks = [" ".join(words[i:i+size]) for i in range(0, len(words), size)]
    return chunks

# If file is uploaded, process it:
if uploaded_file:
    chunks = chunk_text(text)
    embeddings = model.encode(chunks)
    
    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    
    # User query input
    query = st.text_input("Ask a question about your study material")
    
    if query:
        query_vec = model.encode([query])
        distances, indices = index.search(np.array(query_vec), 3)  # Return top 3 matches
        st.write("Relevant excerpts from your PDF:")
        for idx in indices[0]:
            st.write(chunks[idx])
from transformers import pipeline

# Load the question-answering AI model  
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
if query:
    # Use the most relevant text chunk as the context
    context = chunks[indices[0][0]]  # The best matching chunk
    # Get AI-generated answer
    answer = qa_pipeline({'context': context, 'question': query})
    st.write("AI-Powered Answer:")
    st.write(answer['answer']) 