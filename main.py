import os
import re
import hashlib
import sqlite3
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def generate(contents, models=None):
    if models is None:
        models = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    last_error = None
    for model in models:
        try:
            return client.models.generate_content(model=model, contents=contents)
        except Exception as e:
            last_error = e
    raise last_error

os.makedirs("chroma_db", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

def db():
    conn = sqlite3.connect("chroma_db/book.db")
    conn.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, filename TEXT, text TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS uploads (hash TEXT PRIMARY KEY, filename TEXT)")
    return conn

app = FastAPI(title="Provision RAG")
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
def upload_page(file: UploadFile = File(...)):
    file_bytes = file.file.read()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    conn = db()
    exists = conn.execute("SELECT filename FROM uploads WHERE hash=?", (file_hash,)).fetchone()
    if exists:
        conn.close()
        return {"filename": file.filename, "chunks_saved": 0, "extracted_text": "Already uploaded before. Duplicate stopped."}

    with open(f"uploads/{file.filename}", "wb") as buffer:
        buffer.write(file_bytes)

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

    response = generate([types.Part.from_bytes(data=file_bytes, mime_type=mime), prompt])
    text = response.text or ""
    chunks = chunk_text(text)

    conn.executemany("INSERT INTO chunks (filename, text) VALUES (?, ?)",
                     [(file.filename, chunk) for chunk in chunks])
    conn.execute("INSERT INTO uploads (hash, filename) VALUES (?, ?)", (file_hash, file.filename))
    conn.commit()
    conn.close()

    return {"filename": file.filename, "chunks_saved": len(chunks), "extracted_text": text}

@app.get("/ask")
def ask(question: str):
    conn = db()
    rows = conn.execute("SELECT text FROM chunks").fetchall()
    conn.close()
    all_chunks = [row[0] for row in rows]

    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    words = words - {"how","much","did","the","is","what","who","when","for","and"}

    def score(chunk):
        return len(words & set(re.findall(r"[a-z0-9]+", chunk.lower())))

    ranked = sorted(all_chunks, key=score, reverse=True)
    top = [c for c in ranked if score(c) > 0][:10] or ranked[:10]
    context = "\n".join(top)

    prompt = f"""Answer the question using ONLY the records below.
If answer is not in records, say: I did not find it in the book.

Records:
{context}

Question: {question}"""

    response = generate(prompt, models=["gemini-3.5-flash-lite", "gemini-3.5-flash"])
    return {"question": question, "answer": response.text, "source_chunks": top}

@app.get("/clear")
def clear():
    conn = db()
    conn.execute("DELETE FROM chunks")
    conn.execute("DELETE FROM uploads")
    conn.commit()
    conn.close()
    return {"message": "Database cleared", "chunks_saved": 0}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
