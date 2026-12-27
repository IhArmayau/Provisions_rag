import pysqlite3
import sys
sys.modules["sqlite3"] = pysqlite3

import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# RAG database, saved in folder chroma_db
chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_or_create_collection(name="provision_book")

app = FastAPI(title="Provision RAG")
os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

def chunk_text(text):
    lines = [line.strip() for line in text.split("\n") if len(line.strip()) > 3]
    chunks = []
    for line in lines:
        if len(line) <= 500:
            chunks.append(line)
        else:
            for i in range(0, len(line), 450):
                chunks.append(line[i:i+500])
    return chunks

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/upload-page")
async def upload_page(file: UploadFile = File(...)):
    path = f"uploads/{file.filename}"
    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    with open(path, "rb") as f:
        file_bytes = f.read()

    name = file.filename.lower()
    if name.endswith(".pdf"):
        mime = "application/pdf"
    elif name.endswith(".png"):
        mime = "image/png"
    elif name.endswith(".webp"):
        mime = "image/webp"
    else:
        mime = "image/jpeg"

    prompt = """Read this document carefully, including handwriting.
Do NOT summarize. Extract ALL text and ALL records exactly as written.
Write ONE record or ONE idea per line.
For provision book use: Date | Customer | Item | Quantity | Price | Total | Paid/Credit
For simple notes keep original form, example: Musa loan 50,000
Include tables, numbers, times, and lists, one row per line.
Use context to infer unclear handwriting, names, words, and numbers.
Never write [unclear]. Always give your best reading.
Check every number carefully, including commas and zeros."""

    # Stronger model for reading handwriting
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=[types.Part.from_bytes(data=file_bytes, mime_type=mime), prompt]
    )
    text = response.text

    # CHUNK + SAVE to RAG database
    chunks = chunk_text(text)
    collection.add(
        documents=chunks,
        metadatas=[{"filename": file.filename} for _ in chunks],
        ids=[str(uuid.uuid4()) for _ in chunks]
    )

    return {"filename": file.filename, "chunks_saved": len(chunks), "extracted_text": text}

@app.get("/ask")
def ask(question: str):
    # RETRIEVE: search book for relevant chunks
    results = collection.query(query_texts=[question], n_results=5)
    context = "\n".join(results["documents"][0])

    # GENERATE: answer only from book
    prompt = f"""Answer the question using ONLY the records below.
If answer is not in records, say: I did not find it in the book.

Records:
{context}

Question: {question}"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return {"question": question, "answer": response.text, "source_chunks": results["documents"][0]}

@app.get("/clear")
def clear():
    global collection
    chroma.delete_collection(name="provision_book")
    collection = chroma.get_or_create_collection(name="provision_book")
    return {"message": "Database cleared", "chunks_saved": collection.count()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
