from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

import os
import fitz
import requests

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# LOAD ENV
# =========================
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL = "openai/gpt-3.5-turbo"

# =========================
# FASTAPI
# =========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# GLOBAL STORAGE
# =========================
pdf_chunks = []
vectorizer = TfidfVectorizer()
tfidf_matrix = None


# =========================
# TEXT CHUNKING
# =========================
def chunk_text(text, chunk_size=200):
    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


# =========================
# HOME
# =========================
@app.get("/")
def home():
    return {"message": "PDF Chatbot Backend Running 🚀"}


# =========================
# UPLOAD PDF
# =========================
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global pdf_chunks, tfidf_matrix

    pdf_bytes = await file.read()

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    text = ""

    for page in doc:
        text += page.get_text()

    pdf_chunks = chunk_text(text)

    tfidf_matrix = vectorizer.fit_transform(pdf_chunks)

    return {
        "message": "PDF uploaded successfully",
        "chunks": len(pdf_chunks)
    }


# =========================
# REQUEST MODEL
# =========================
class Query(BaseModel):
    question: str


# =========================
# ASK QUESTION
# =========================
@app.post("/ask")
def ask_question(query: Query):
    global pdf_chunks, tfidf_matrix

    if tfidf_matrix is None:
        return {"answer": "Please upload a PDF first."}

    # Convert question into vector
    query_vector = vectorizer.transform([query.question])

    # Similarity search
    similarities = cosine_similarity(query_vector, tfidf_matrix)

    top_indices = similarities[0].argsort()[-3:][::-1]

    context = "\n".join([pdf_chunks[i] for i in top_indices])

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the context below.

Context:
{context}

Question:
{query.question}
"""

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:3000",
        "X-Title": "PDF Chatbot"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload
        )

        result = response.json()

        answer = result["choices"][0]["message"]["content"]

        return {"answer": answer}

    except Exception as e:
        return {"answer": f"Error: {str(e)}"}