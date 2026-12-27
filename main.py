import os
import re
import json
import math
import hashlib
import sqlite3
from datetime import date, datetime
from zoneinfo import ZoneInfo
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
LAGOS = ZoneInfo("Africa/Lagos")

def today():
    return datetime.now(LAGOS).date()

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
    conn.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, filename TEXT, text TEXT, embedding TEXT, created TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS uploads (hash TEXT PRIMARY KEY, filename TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS signatures (id INTEGER PRIMARY KEY, name TEXT, amount TEXT, signature TEXT, created TEXT, record_id INTEGER, kind TEXT)")
    cols = [r[1] for r in conn.execute("PRAGMA table_info(chunks)")]
    if "embedding" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding TEXT")
    if "created" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN created TEXT")
    cols = [r[1] for r in conn.execute("PRAGMA table_info(signatures)")]
    if "record_id" not in cols:
        conn.execute("ALTER TABLE signatures ADD COLUMN record_id INTEGER")
    if "kind" not in cols:
        conn.execute("ALTER TABLE signatures ADD COLUMN kind TEXT")
    return conn

app = FastAPI(title="SmartBook")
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

def save_chunks(conn, filename, chunks):
    existing = {r[0].strip().lower() for r in conn.execute("SELECT text FROM chunks")}
    chunks = [c for c in chunks if c.strip().lower() not in existing]
    vectors = embed(chunks, "RETRIEVAL_DOCUMENT") if chunks else None
    for i, chunk in enumerate(chunks):
        vec = json.dumps(vectors[i]) if vectors else None
        conn.execute("INSERT INTO chunks (filename, text, embedding, created) VALUES (?, ?, ?, ?)",
                     (filename, chunk, vec, str(today())))
    return len(chunks)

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
        return {"filename": file.filename, "chunks_saved": 0, "extracted_text": "This page was already uploaded."}
    with open(f"uploads/{file.filename}", "wb") as buffer:
        buffer.write(file_bytes)
    name = file.filename.lower()
    mime = "application/pdf" if name.endswith(".pdf") else "image/png" if name.endswith(".png") else "image/webp" if name.endswith(".webp") else "image/jpeg"
    prompt = f"""Today is {today()}. Read this document carefully, including handwriting.
Do NOT summarize. Extract ALL text and ALL records exactly as written.
Write ONE record or ONE idea per line.
For provision book use: Date | Customer | Item | Quantity | Price | Total | Paid/Credit
For simple notes keep original form, example: Musa loan 50,000
Include tables, numbers, phone numbers, times, and lists, one row per line.
Use context to infer unclear handwriting, names, words, and numbers.
Never write [unclear]. Always give your best reading.
Check every number carefully, including commas and zeros."""
    response = generate([types.Part.from_bytes(data=file_bytes, mime_type=mime), prompt])
    text = response.text or ""
    saved = save_chunks(conn, file.filename, chunk_text(text))
    conn.execute("INSERT INTO uploads (hash, filename) VALUES (?, ?)", (file_hash, file.filename))
    conn.commit(); conn.close()
    return {"filename": file.filename, "chunks_saved": saved, "extracted_text": text}

class TextIn(BaseModel):
    text: str

@app.post("/add-text")
def add_text_post(data: TextIn):
    conn = db(); saved = save_chunks(conn, "typed", chunk_text(data.text)); conn.commit(); conn.close()
    return {"chunks_saved": saved, "extracted_text": data.text}

@app.get("/add-text")
def add_text_get(text: str):
    return add_text_post(TextIn(text=text))

class SignatureIn(BaseModel):
    name: str
    amount: str = ""
    kind: str = "loan"
    signature: str

@app.post("/signature")
def save_signature(data: SignatureIn):
    name, amount = data.name.strip(), data.amount.strip()
    digits = re.sub(r"[^0-9]", "", amount)
    if digits:
        amount = f"{int(digits):,}"
    kind = data.kind.strip().lower() if data.kind.strip().lower() in ("loan", "paid") else "loan"
    text = f"{name} {kind} {amount} (signed)" if amount else f"{name} {kind} (signed)"
    conn = db()
    vecs = embed([text], "RETRIEVAL_DOCUMENT")
    cur = conn.execute("INSERT INTO chunks (filename, text, embedding, created) VALUES (?, ?, ?, ?)",
                       ("signed", text, json.dumps(vecs[0]) if vecs else None, str(today())))
    record_id = cur.lastrowid
    conn.execute("INSERT INTO signatures (name, amount, signature, created, record_id, kind) VALUES (?, ?, ?, ?, ?, ?)",
                 (name, amount, data.signature,
                  datetime.now(LAGOS).strftime("%Y-%m-%d %H:%M"), record_id, kind))
    conn.commit(); conn.close()
    return {"message": "Record and signature saved", "record": text, "record_id": record_id}

@app.get("/signatures")
def signatures(limit: int = 20):
    conn = db()
    rows = conn.execute("""SELECT s.id, s.name, s.amount, s.signature, s.created, s.kind, s.record_id, c.text
        FROM signatures s LEFT JOIN chunks c ON c.id = s.record_id ORDER BY s.id DESC LIMIT ?""", (limit,)).fetchall()
    conn.close()
    return {"signatures": [{"id": r[0], "name": r[1], "amount": r[2], "signature": r[3],
                            "created": r[4], "kind": r[5], "record_id": r[6], "record": r[7]} for r in rows]}

@app.get("/records")
def records(limit: int = 100):
    conn = db()
    rows = conn.execute("SELECT id, text, filename, created FROM chunks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return {"records": [{"id": r[0], "text": r[1], "source": r[2], "date_saved": r[3]} for r in rows]}

@app.get("/delete/{record_id}")
def delete_record(record_id: int):
    conn = db()
    conn.execute("DELETE FROM signatures WHERE record_id=?", (record_id,))
    conn.execute("DELETE FROM chunks WHERE id=?", (record_id,))
    conn.commit(); conn.close()
    return {"message": "Record deleted"}

@app.get("/stats")
def stats():
    conn = db()
    total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    pages = conn.execute("SELECT COUNT(*) FROM uploads").fetchone()[0]
    conn.close()
    return {"total_records": total, "pages_uploaded": pages}

@app.get("/ask")
def ask(question: str):
    conn = db()
    rows = conn.execute("SELECT id, text, embedding, created FROM chunks ORDER BY id").fetchall()
    missing = [(r[0], r[1]) for r in rows if not r[2]]
    if missing:
        vectors = embed([t for _, t in missing], "RETRIEVAL_DOCUMENT")
        if vectors:
            for (cid, _), vec in zip(missing, vectors):
                conn.execute("UPDATE chunks SET embedding=? WHERE id=?", (json.dumps(vec), cid))
            conn.commit()
            rows = conn.execute("SELECT id, text, embedding, created FROM chunks ORDER BY id").fetchall()
    conn.close()
    if not rows:
        return {"question": question, "answer": "Your book is empty. Upload a page or save a note first.", "source_chunks": [], "signatures": []}

    all_chunks = [f"[{r[3]}] {r[1]}" if r[3] else r[1] for r in rows]
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    words -= {"how","much","did","the","is","what","who","when","for","and","me","show","tell","all","any","please","nawa","wane","yaushe","ya"}
    loan = {"loan","borrow","credit","debt","owe","owes","bashi","karba","karbi","karɓa"}
    paid = {"pay","paid","give","gave","payment","biya","bada"}
    synonyms = {w: loan for w in loan}
    synonyms.update({w: paid for w in paid})
    synonyms.update({
        "buy": {"buy","bought","purchase","sold","sale","saya"},
        "bought": {"buy","bought","purchase","sold","sale","saya"},
        "saya": {"buy","bought","purchase","sold","sale","saya"},
        "phone": {"phone","number","call","lamba"},
        "price": {"price","cost","farashi"},
    })
    search_words = set(words)
    for w in list(words):
        search_words |= synonyms.get(w, set())

    qvec_list = embed([question], "RETRIEVAL_QUERY")
    qvec = qvec_list[0] if qvec_list else None
    scored = []
    for _, text, emb, created in rows:
        keyword = len(search_words & set(re.findall(r"[a-z0-9]+", text.lower())))
        vector = cosine(qvec, json.loads(emb)) if qvec and emb else 0
        display = f"[{created}] {text}" if created else text
        scored.append((keyword * 1.0 + vector, keyword, vector, display))
    ranked = sorted(scored, key=lambda x: x[0], reverse=True)
    matched = [t for s, k, v, t in ranked if k > 0 or v > 0.55]

    complex_words = {"total","calculate","sum","add","minus","balance","remaining","left","compare","difference","more","less","highest","lowest","biggest","everyone","list","who","owe","owes","debt","profit","today","yesterday","summary","report","bashi","jimla"}
    if words & complex_words or len(words) <= 1:
        top = all_chunks if len(all_chunks) <= 200 else (matched[:50] or all_chunks[:50])
    else:
        top = matched[:20] or [t for _, _, _, t in ranked[:10]]

    prompt = f"""You are a smart assistant for a shop owner's book. Today is {today()}.
Answer using ONLY the records below. Never invent records, amounts, dates, or phone numbers.
Each record starts with [date saved] for your reference only.
Records can be anything: sales, loan, notes, phone, meeting, price, reminder, CV, document.

Rules:
- Answer the question directly. Summarize in your own words.
- Do NOT dump or copy all records. Do NOT repeat the record list.
- Never write dates in [brackets]. Only mention date if user asks when, or for a loan/payment record. Format: 27 Dec 2026.
- If question is just a name/topic, give a short summary of related records, not every line.
- Example "Habibu skill": group skills with short bullets, e.g. AI/ML, Mobile, Backend.
- Calculations: show each amount, show working, then final total. Example: 50,000 + 30,000 = 80,000
- loan = borrow = credit = debt = owe = bashi = karba/karbi. Paid = biya. Buy = saya.
- Balance = borrowed/credit MINUS paid.
- Summary/report: group by person, give total loan, total paid, balance, highest debtor.
- Answer in same language as question: Hausa question, Hausa answer. English, English.
- Short, clear, professional. Commas in numbers. Maximum 10 lines unless user asks to list all.
- Only say "I did not find it in the book" if truly no relevant record.

Records:
{chr(10).join(top)}

Question: {question}"""
    models = ["gemini-3.5-flash", "gemini-3.5-flash-lite"] if words & complex_words else ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    response = generate(prompt, models=models)

    conn = db()
    sig_rows = conn.execute("""SELECT s.name, s.amount, s.signature, s.created, s.kind, c.text
        FROM signatures s LEFT JOIN chunks c ON c.id = s.record_id ORDER BY s.id DESC""").fetchall()
    conn.close()
    sigs = [{"name": r[0], "amount": r[1], "signature": r[2], "created": r[3], "kind": r[4], "record": r[5]}
            for r in sig_rows if r[0].lower() in question.lower()][:3]
    return {"question": question, "answer": response.text, "source_chunks": matched[:5], "signatures": sigs}

@app.get("/clear")
def clear():
    conn = db()
    conn.execute("DELETE FROM chunks"); conn.execute("DELETE FROM uploads"); conn.execute("DELETE FROM signatures")
    conn.commit(); conn.close()
    return {"message": "Book cleared", "chunks_saved": 0}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
