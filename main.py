import os
import re
import json
import math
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

def embed(texts, task):
    # Returns list of vectors, or None if embedding fails (keyword still works)
    try:
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=768),
        )
        return [e.values for e in result.embeddings]
    except Exception:
        return None

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0

os.makedirs("chroma_db", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

def db():
    conn = sqlite3.connect("chroma_db/book.db")
    conn.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, filename TEXT, text TEXT, embedding TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS uploads (hash TEXT PRIMARY KEY, filename TEXT)")
    # Upgrade old database
    cols = [r[1] for r in conn.execute("PRAGMA table_info(chunks)")]
    if "embedding" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding TEXT")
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

    vectors = embed(chunks, "RETRIEVAL_DOCUMENT") if chunks else None

    for i, chunk in enumerate(chunks):
        vec = json.dumps(vectors[i]) if vectors else None
        conn.execute("INSERT INTO chunks (filename, text, embedding) VALUES (?, ?, ?)",
                     (file.filename, chunk, vec))
    conn.execute("INSERT INTO uploads (hash, filename) VALUES (?, ?)", (file_hash, file.filename))
    conn.commit()
    conn.close()

    return {"filename": file.filename, "chunks_saved": len(chunks), "extracted_text": text}

@app.get("/ask")
def ask(question: str):
    conn = db()
    rows = conn.execute("SELECT id, text, embedding FROM chunks ORDER BY id").fetchall()

    # Backfill vector for old records saved before hybrid
    missing = [(r[0], r[1]) for r in rows if not r[2]]
    if missing:
        vectors = embed([t for _, t in missing], "RETRIEVAL_DOCUMENT")
        if vectors:
            for (cid, _), vec in zip(missing, vectors):
                conn.execute("UPDATE chunks SET embedding=? WHERE id=?", (json.dumps(vec), cid))
            conn.commit()
            rows = conn.execute("SELECT id, text, embedding FROM chunks ORDER BY id").fetchall()
    conn.close()

    all_chunks = [r[1] for r in rows]

    q = question.lower()
    words = set(re.findall(r"[a-z0-9]+", q))
    words = words - {"how","much","did","the","is","what","who","when","for","and","me","show","tell","all","any"}

    synonyms = {
        "loan": {"loan","borrow","credit","debt","owe","owes"},
        "borrow": {"loan","borrow","credit","debt","owe","owes"},
        "credit": {"loan","borrow","credit","debt","owe","owes"},
        "debt": {"loan","borrow","credit","debt","owe","owes"},
        "owe": {"loan","borrow","credit","debt","owe","owes"},
        "pay": {"pay","paid","give","gave","payment"},
        "paid": {"pay","paid","give","gave","payment"},
        "buy": {"buy","bought","purchase","sold","sale"},
        "bought": {"buy","bought","purchase","sold","sale"},
    }
    search_words = set(words)
    for w in list(words):
        search_words |= synonyms.get(w, set())

    # Vector search by meaning
    qvec_list = embed([question], "RETRIEVAL_QUERY")
    qvec = qvec_list[0] if qvec_list else None

    scored = []
    for _, text, emb in rows:
        keyword = len(search_words & set(re.findall(r"[a-z0-9]+", text.lower())))
        vector = cosine(qvec, json.loads(emb)) if qvec and emb else 0
        # Hybrid score: exact name/word strong, meaning helps
        score = keyword * 1.0 + vector
        scored.append((score, keyword, vector, text))

    ranked = sorted(scored, key=lambda x: x[0], reverse=True)
    matched = [t for s, k, v, t in ranked if k > 0 or v > 0.55]

    complex_words = {"total","calculate","sum","add","minus","balance","remaining","left",
                     "compare","difference","more","less","highest","lowest","biggest",
                     "everyone","all","list","who","owe","owes","debt","profit","today","yesterday"}
    if words & complex_words or len(words) <= 1:
        top = matched[:50] if matched else all_chunks[:50]
        if len(all_chunks) <= 200:
            top = all_chunks
    else:
        top = matched[:20] or [t for _, _, _, t in ranked[:10]]

    context = "\n".join(top)

    prompt = f"""You are a smart assistant for a provision shop book.
Answer using ONLY the records below. Never invent records or amounts.

Rules:
- If question is just a name, list ALL records about that person and calculate their total.
- For calculations: show each amount, show addition/subtraction, then final total clearly.
  Example: 50,000 + 30,000 = 80,000
- Understand similar meanings: loan = borrow = credit = debt = owe.
  Paid = pay = give money back. Buy = bought.
- For balance: money borrowed/credit MINUS money paid/given back.
- For compare/highest/lowest: check all given records carefully.
- If date/time is in records, use it. If not, say date not in book.
- Answer in same language as question. If question is Hausa, answer in Hausa.
- Be short and clear. Use commas in numbers, example 50,000.
- Only say "I did not find it in the book" if truly no relevant record exists.
  If records exist, answer from them, do not refuse.

Records:
{context}

Question: {question}"""

    if words & complex_words:
        models = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    else:
        models = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

    response = generate(prompt, models=models)
    return {"question": question, "answer": response.text, "source_chunks": top[:10]}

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
