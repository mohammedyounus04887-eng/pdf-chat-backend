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

MODEL = "mistralai/mistral-7b-instruct"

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
    return {
        "message": "PDF Chatbot Backend Running 🚀"
    }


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
async def ask_question(query: Query):

    global pdf_chunks, tfidf_matrix

    try:

        if not pdf_chunks:
            return {
                "answer": "Please upload a PDF first"
            }

        question = query.question

        # =========================
        # FIND MOST RELEVANT CHUNK
        # =========================
        question_vector = vectorizer.transform([question])

        similarities = cosine_similarity(
            question_vector,
            tfidf_matrix
        )

        best_index = similarities.argmax()

        context = pdf_chunks[best_index]

        # =========================
        # PROMPT
        # =========================
        prompt = f"""
        Answer the question using the PDF context below.

        PDF Context:
        {context}

        Question:
        {question}

        Give a clear answer.
        """

        # =========================
        # AI REQUEST
        # =========================
        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
            },
        )

        result = response.json()

        print(result)

        # =========================
        # SAFE RESPONSE
        # =========================
        if "choices" in result:

            answer = result["choices"][0]["message"]["content"]

        elif "error" in result:

            answer = result["error"].get(
                "message",
                "OpenRouter API Error"
            )

        else:

            answer = str(result)

        return {
            "answer": answer
        }

    except Exception as e:

        return {
            "answer": f"Error: {str(e)}"
        }