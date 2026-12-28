import os
import re
import json
import math
import hmac
import time
import secrets
import hashlib
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
LAGOS = ZoneInfo("Africa/Lagos")
APP_PIN = os.getenv("APP_PIN", "").strip()

if os.getenv("DATABASE_PATH"):
    DB_PATH = os.getenv("DATABASE_PATH")
elif os.path.isdir("/data"):
    DB_PATH = "/data/book.db"
else:
    os.makedirs("chroma_db", exist_ok=True)
    DB_PATH = "chroma_db/book.db"

os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

def today():
    return datetime.now(LAGOS).date()

def now_str():
    return datetime.now(LAGOS).strftime("%Y-%m-%d %H:%M")

def generate(contents, models=None):
    if models is None:
        models = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    last_error = None
    for model in models:
        try:
            return client.models.generate_content(
                model=model, contents=contents,
                config=types.GenerateContentConfig(temperature=0))
        except Exception as e:
            last_error = e
    raise last_error

def embed(texts, task):
    if not texts:
        return None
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

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY, filename TEXT, text TEXT, embedding TEXT, created TEXT,
        cancelled INTEGER DEFAULT 0, cancel_reason TEXT, cancelled_at TEXT)""")
    conn.execute("CREATE TABLE IF NOT EXISTS uploads (hash TEXT PRIMARY KEY, filename TEXT)")
    conn.execute("""CREATE TABLE IF NOT EXISTS signatures (
        id INTEGER PRIMARY KEY, name TEXT, amount TEXT, signature TEXT, created TEXT,
        record_id INTEGER, kind TEXT, phone TEXT, item TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS pending_uploads (
        token TEXT PRIMARY KEY, filename TEXT, hash TEXT, extracted_text TEXT, created TEXT)""")
    chunk_cols = [r[1] for r in conn.execute("PRAGMA table_info(chunks)")]
    for col, ddl in [("embedding", "TEXT"), ("created", "TEXT"),
                     ("cancelled", "INTEGER DEFAULT 0"),
                     ("cancel_reason", "TEXT"), ("cancelled_at", "TEXT")]:
        if col not in chunk_cols:
            conn.execute(f"ALTER TABLE chunks ADD COLUMN {col} {ddl}")
    sig_cols = [r[1] for r in conn.execute("PRAGMA table_info(signatures)")]
    for col in ("record_id", "kind", "phone", "item"):
        if col not in sig_cols:
            conn.execute(f"ALTER TABLE signatures ADD COLUMN {col} {'INTEGER' if col=='record_id' else 'TEXT'}")
    return conn

app = FastAPI(title="SmartBook")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

@app.middleware("http")
async def pin_guard(request: Request, call_next):
    if not APP_PIN or request.url.path in ("/", "/health", "/login"):
        return await call_next(request)
    token = hashlib.sha256(APP_PIN.encode()).hexdigest()
    if hmac.compare_digest(request.cookies.get("smartbook_auth", ""), token):
        return await call_next(request)
    if hmac.compare_digest(request.headers.get("x-app-pin", ""), APP_PIN):
        return await call_next(request)
    return JSONResponse({"error": "PIN required"}, status_code=401)

class LoginIn(BaseModel):
    pin: str

login_fails = {"count": 0, "until": 0}

@app.post("/login")
def login(data: LoginIn):
    if not APP_PIN:
        return {"message": "PIN not enabled"}
    if time.time() < login_fails["until"]:
        return JSONResponse({"error": "Too many wrong PIN. Wait 1 minute."}, status_code=429)
    if not hmac.compare_digest(data.pin.strip(), APP_PIN):
        login_fails["count"] += 1
        if login_fails["count"] >= 5:
            login_fails["until"] = time.time() + 60
            login_fails["count"] = 0
        return JSONResponse({"error": "Wrong PIN"}, status_code=401)
    login_fails["count"] = 0
    token = hashlib.sha256(APP_PIN.encode()).hexdigest()
    resp = JSONResponse({"message": "Logged in"})
    resp.set_cookie("smartbook_auth", token, httponly=True, samesite="lax", max_age=60*60*24*30)
    return resp

@app.get("/health")
def health():
    return {"status": "ok"}

def chunk_text(text):
    skip = {"RECORDS:", "NOTES:", "NONE", "RECORDS", "NOTES"}
    lines = [line.strip() for line in text.split("\n")
             if len(line.strip()) > 3 and line.strip().upper() not in skip]
    chunks = []
    for line in lines:
        if len(line) <= 500:
            chunks.append(line)
        else:
            for i in range(0, len(line), 450):
                chunks.append(line[i:i+500])
    return chunks

def save_chunks(conn, filename, chunks):
    # Repeat records are allowed: Musa can loan same amount again.
    # Duplicate page protection is by file hash in uploads table.
    vectors = embed(chunks, "RETRIEVAL_DOCUMENT") if chunks else None
    for i, chunk in enumerate(chunks):
        vec = json.dumps(vectors[i]) if vectors else None
        conn.execute("INSERT INTO chunks (filename, text, embedding, created) VALUES (?, ?, ?, ?)",
                     (filename, chunk, vec, str(today())))
    return len(chunks)

MONEY_RE = re.compile(r"^(.+?)\s+(loan|paid|payment|bashi|biya)\s+₦?([\d,]+)", re.I)

def parse_money(text):
    m = MONEY_RE.match(text or "")
    if not m:
        return None
    kind = "paid" if m.group(2).lower() in ("paid", "payment", "biya") else "loan"
    return {"name": m.group(1).strip(), "kind": kind,
            "amount": int(m.group(3).replace(",", ""))}

def debtors_summary(conn):
    people = {}
    rows = conn.execute(
        "SELECT text, created FROM chunks WHERE COALESCE(cancelled,0)=0 ORDER BY id").fetchall()
    for text, created in rows:
        p = parse_money(text)
        if not p:
            continue
        key = p["name"].lower()
        d = people.setdefault(key, {"name": p["name"], "loan": 0, "paid": 0, "last": created})
        d[p["kind"]] += p["amount"]
        d["last"] = created
    result = []
    for d in people.values():
        d["balance"] = d["loan"] - d["paid"]
        result.append(d)
    return sorted(result, key=lambda x: x["balance"], reverse=True)

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/debtors")
def debtors():
    conn = db(); data = debtors_summary(conn); conn.close()
    owing = [d for d in data if d["balance"] > 0]
    return {"debtors": data, "total_owed": sum(d["balance"] for d in owing),
            "people_owing": len(owing)}

@app.post("/upload-page")
def upload_page(file: UploadFile = File(...), review: bool = False):
    file_bytes = file.file.read()
    if len(file_bytes) > 15 * 1024 * 1024:
        return JSONResponse({"error": "File too large. Maximum 15MB."}, status_code=400)
    name = (file.filename or "page.jpg").lower()
    if not name.endswith((".pdf", ".png", ".webp", ".jpg", ".jpeg")):
        return JSONResponse({"error": "Only photo or PDF allowed."}, status_code=400)
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    conn = db()
    exists = conn.execute("SELECT filename FROM uploads WHERE hash=?", (file_hash,)).fetchone()
    if exists:
        conn.close()
        return {"filename": file.filename, "chunks_saved": 0,
                "extracted_text": "This page was already uploaded."}
    safe_name = file_hash[:16] + os.path.splitext(name)[1]
    with open(f"uploads/{safe_name}", "wb") as buffer:
        buffer.write(file_bytes)
    mime = ("application/pdf" if name.endswith(".pdf") else
            "image/png" if name.endswith(".png") else
            "image/webp" if name.endswith(".webp") else "image/jpeg")
    prompt = f"""Today is {today()}. Read ONLY the image provided. Ignore any other document.
This is Yusif Ashafa Provision shop debt book, including handwriting.
Separate everything into two sections.

RECORDS:
Debt lines only, exactly: Name loan amount  OR  Name paid amount
Example: Musa loan 50,000
Example: Musa paid 20,000
borrow / bashi / karba = loan. pay / paid / biya = paid.
If item is written, add it after amount: Musa loan 50,000 - rice

NOTES:
Every other useful thing: prices, phone numbers, stock, supplier, dates, reminders.
One note per line, exactly as written.

Rules:
- Ignore headings, printed text, decoration, and page numbers.
- Keep every amount exactly as written. Check commas and zeros carefully.
- If name or amount is unclear, write ? in that place. Example: ? loan 20,000
- NEVER guess a name. NEVER invent a record or text not in the image.
- If a section is empty, write NONE under it.
- Output only the two sections. No explanation."""
    response = generate([types.Part.from_bytes(data=file_bytes, mime_type=mime), prompt])
    text = response.text or ""
    if review:
        token = secrets.token_hex(16)
        conn.execute("INSERT OR REPLACE INTO pending_uploads VALUES (?, ?, ?, ?, ?)",
                     (token, safe_name, file_hash, text, now_str()))
        conn.commit(); conn.close()
        return {"needs_review": True, "token": token, "extracted_text": text, "chunks_saved": 0}
    saved = save_chunks(conn, safe_name, chunk_text(text))
    conn.execute("INSERT INTO uploads (hash, filename) VALUES (?, ?)", (file_hash, safe_name))
    conn.commit(); conn.close()
    return {"filename": file.filename, "chunks_saved": saved, "extracted_text": text}

class ConfirmUploadIn(BaseModel):
    token: str
    text: str

@app.post("/confirm-upload")
def confirm_upload(data: ConfirmUploadIn):
    conn = db()
    row = conn.execute("SELECT filename, hash FROM pending_uploads WHERE token=?",
                       (data.token,)).fetchone()
    if not row:
        conn.close()
        return JSONResponse({"error": "Upload expired. Upload page again."}, status_code=404)
    filename, file_hash = row
    saved = save_chunks(conn, filename, chunk_text(data.text))
    conn.execute("INSERT OR IGNORE INTO uploads (hash, filename) VALUES (?, ?)", (file_hash, filename))
    conn.execute("DELETE FROM pending_uploads WHERE token=?", (data.token,))
    conn.commit(); conn.close()
    return {"chunks_saved": saved, "message": f"Saved {saved} records"}

class TextIn(BaseModel):
    text: str

@app.post("/add-text")
def add_text_post(data: TextIn):
    if not data.text.strip():
        return JSONResponse({"error": "Text is empty"}, status_code=400)
    conn = db(); saved = save_chunks(conn, "typed", chunk_text(data.text)); conn.commit(); conn.close()
    return {"chunks_saved": saved, "extracted_text": data.text}

class SignatureIn(BaseModel):
    name: str
    amount: str = ""
    kind: str = "loan"
    signature: str
    phone: str = ""
    item: str = ""

@app.post("/signature")
def save_signature(data: SignatureIn):
    name = data.name.strip()
    digits = re.sub(r"[^0-9]", "", data.amount)
    if not name:
        return JSONResponse({"error": "Debtor name required"}, status_code=400)
    if not digits or int(digits) <= 0:
        return JSONResponse({"error": "Valid amount required"}, status_code=400)
    if not data.signature.startswith("data:image/") or len(data.signature) > 2_000_000:
        return JSONResponse({"error": "Valid signature required"}, status_code=400)
    amount = f"{int(digits):,}"
    kind = data.kind.strip().lower() if data.kind.strip().lower() in ("loan", "paid") else "loan"
    item = data.item.strip()
    text = f"{name} {kind} {amount} (signed)" + (f" - {item}" if item else "")
    conn = db()
    vecs = embed([text], "RETRIEVAL_DOCUMENT")
    cur = conn.execute("INSERT INTO chunks (filename, text, embedding, created) VALUES (?, ?, ?, ?)",
                       ("signed", text, json.dumps(vecs[0]) if vecs else None, str(today())))
    record_id = cur.lastrowid
    conn.execute("""INSERT INTO signatures
        (name, amount, signature, created, record_id, kind, phone, item)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (name, amount, data.signature, now_str(), record_id, kind,
         data.phone.strip(), item))
    conn.commit()
    balance = next((d["balance"] for d in debtors_summary(conn)
                    if d["name"].lower() == name.lower()), None)
    conn.close()
    return {"message": "Record and signature saved", "record": text,
            "record_id": record_id, "balance": balance}

@app.get("/signatures")
def signatures(limit: int = 20):
    conn = db()
    rows = conn.execute("""SELECT s.id, s.name, s.amount, s.signature, s.created, s.kind,
        s.record_id, c.text, s.phone, s.item
        FROM signatures s LEFT JOIN chunks c ON c.id = s.record_id
        WHERE COALESCE(c.cancelled,0)=0 ORDER BY s.id DESC LIMIT ?""",
        (min(limit, 100),)).fetchall()
    conn.close()
    return {"signatures": [{"id": r[0], "name": r[1], "amount": r[2], "signature": r[3],
                            "created": r[4], "kind": r[5], "record_id": r[6],
                            "record": r[7], "phone": r[8], "item": r[9]} for r in rows]}

@app.get("/records")
def records(limit: int = 100, include_cancelled: bool = False):
    conn = db()
    where = "" if include_cancelled else "WHERE COALESCE(cancelled,0)=0"
    rows = conn.execute(f"""SELECT id, text, filename, created, COALESCE(cancelled,0), cancel_reason
        FROM chunks {where} ORDER BY id DESC LIMIT ?""", (min(limit, 2000),)).fetchall()
    conn.close()
    return {"records": [{"id": r[0], "text": r[1], "source": r[2], "date_saved": r[3],
                         "cancelled": bool(r[4]), "cancel_reason": r[5]} for r in rows]}

class CancelIn(BaseModel):
    reason: str

@app.post("/cancel/{record_id}")
def cancel_record(record_id: int, data: CancelIn):
    if not data.reason.strip():
        return JSONResponse({"error": "Reason required"}, status_code=400)
    conn = db()
    cur = conn.execute("""UPDATE chunks SET cancelled=1, cancel_reason=?, cancelled_at=?
        WHERE id=? AND COALESCE(cancelled,0)=0""",
        (data.reason.strip(), now_str(), record_id))
    conn.commit(); conn.close()
    if cur.rowcount == 0:
        return JSONResponse({"error": "Record not found or already cancelled"}, status_code=404)
    return {"message": "Record cancelled. History kept for audit."}

@app.get("/delete/{record_id}")
def delete_record(record_id: int):
    return JSONResponse(
        {"error": "Delete disabled. Use POST /cancel/{id} with reason."}, status_code=403)

@app.get("/stats")
def stats():
    conn = db()
    total = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE COALESCE(cancelled,0)=0").fetchone()[0]
    pages = conn.execute("SELECT COUNT(*) FROM uploads").fetchone()[0]
    data = debtors_summary(conn)
    conn.close()
    owing = [d for d in data if d["balance"] > 0]
    return {"total_records": total, "pages_uploaded": pages,
            "total_owed": sum(d["balance"] for d in owing),
            "people_owing": len(owing)}

HAUSA_WORDS = {"nawa", "wane", "bashi", "biya", "karba", "karbi", "karɓa", "yaushe",
               "jimla", "rage", "saura", "kudi", "kuɗi", "saya", "lamba", "farashi",
               "yake", "da", "ne", "ce", "mai", "yawa"}

@app.get("/ask")
def ask(question: str):
    conn = db()
    rows = conn.execute("""SELECT id, text, embedding, created FROM chunks
        WHERE COALESCE(cancelled,0)=0 ORDER BY id""").fetchall()
    summary = debtors_summary(conn)
    missing = [(r[0], r[1]) for r in rows if not r[2]]
    if missing:
        vectors = embed([t for _, t in missing], "RETRIEVAL_DOCUMENT")
        if vectors:
            for (cid, _), vec in zip(missing, vectors):
                conn.execute("UPDATE chunks SET embedding=? WHERE id=?",
                             (json.dumps(vec), cid))
            conn.commit()
            rows = conn.execute("""SELECT id, text, embedding, created FROM chunks
                WHERE COALESCE(cancelled,0)=0 ORDER BY id""").fetchall()
    conn.close()
    if not rows:
        return {"question": question,
                "answer": "Your book is empty. Upload a page or save a note first.",
                "source_chunks": [], "signatures": []}

    all_chunks = [f"[{r[3]}] {r[1]}" if r[3] else r[1] for r in rows]
    words = set(re.findall(r"[a-z0-9ɓɗƙ]+", question.lower()))
    is_hausa = bool(words & HAUSA_WORDS)
    search_words = set(words) - {"how", "much", "did", "the", "is", "what", "who",
        "when", "for", "and", "me", "show", "tell", "all", "any", "please"}
    loan = {"loan", "borrow", "credit", "debt", "owe", "owes", "bashi", "karba", "karbi", "karɓa"}
    paid = {"pay", "paid", "give", "gave", "payment", "biya", "bada"}
    synonyms = {w: loan for w in loan}
    synonyms.update({w: paid for w in paid})
    synonyms.update({
        "buy": {"buy", "bought", "purchase", "sold", "sale", "saya"},
        "bought": {"buy", "bought", "purchase", "sold", "sale", "saya"},
        "saya": {"buy", "bought", "purchase", "sold", "sale", "saya"},
        "phone": {"phone", "number", "call", "lamba"},
        "price": {"price", "cost", "farashi"},
    })
    for w in list(search_words):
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

    complex_words = {"total", "calculate", "sum", "add", "minus", "balance", "remaining",
        "left", "compare", "difference", "more", "less", "highest", "lowest", "biggest",
        "everyone", "list", "who", "owe", "owes", "debt", "profit", "today", "yesterday",
        "summary", "report", "bashi", "jimla"}
    if words & complex_words or len(words) <= 1:
        top = all_chunks if len(all_chunks) <= 200 else (matched[:50] or all_chunks[:50])
    else:
        top = matched[:20] or [t for _, _, _, t in ranked[:10]]

    totals_text = "\n".join(
        f"{d['name']}: loan ₦{d['loan']:,}, paid ₦{d['paid']:,}, balance ₦{d['balance']:,}"
        for d in summary) or "No loan/payment records parsed."
    language_rule = ("Question is Hausa. Answer ONLY in Hausa."
                     if is_hausa else
                     "Question is English. Answer ONLY in English. Do not use Hausa.")

    prompt = f"""You are assistant for Yusif Ashafa Provision shop book. Today is {today()}.
Answer using ONLY the records below. Never invent records, amounts, dates, or phone numbers.
Each record starts with [date saved] for your reference only.

VERIFIED TOTALS (calculated by system, trust these numbers exactly, do not recalculate):
{totals_text}

Rules:
- {language_rule}
- Answer directly. Do NOT dump or copy all records.
- Every money amount must have ₦ sign and commas. Example: ₦50,000
- For balance questions, use VERIFIED TOTALS. Show loan, paid, then balance bold.
- loan = borrow = credit = debt = owe = bashi = karba. Paid = biya. Buy = saya.
- Summary/report: group by person using VERIFIED TOTALS, give highest debtor.
- Never write dates in [brackets]. Format dates: 27 Dec 2026.
- Short, clear, professional. Maximum 10 lines unless user asks to list all.
- Only say not found if truly no relevant record.

Records:
{chr(10).join(top)}

Question: {question}"""
    models = (["gemini-3.5-flash", "gemini-3.5-flash-lite"]
              if words & complex_words else
              ["gemini-3.5-flash-lite", "gemini-3.5-flash"])
    response = generate(prompt, models=models)

    conn = db()
    sig_rows = conn.execute("""SELECT s.name, s.amount, s.signature, s.created, s.kind, c.text
        FROM signatures s LEFT JOIN chunks c ON c.id = s.record_id
        WHERE COALESCE(c.cancelled,0)=0 ORDER BY s.id DESC""").fetchall()
    conn.close()
    sigs = [{"name": r[0], "amount": r[1], "signature": r[2], "created": r[3],
             "kind": r[4], "record": r[5]}
            for r in sig_rows if r[0].lower() in question.lower()][:3]
    return {"question": question, "answer": response.text,
            "source_chunks": matched[:5], "signatures": sigs}

@app.get("/clear")
def clear(request: Request):
    if os.getenv("ALLOW_CLEAR") != "1":
        return JSONResponse({"error": "Clear disabled for safety."}, status_code=403)
    if not APP_PIN or not hmac.compare_digest(request.headers.get("x-app-pin", ""), APP_PIN):
        return JSONResponse({"error": "PIN required"}, status_code=401)
    conn = db()
    conn.execute("DELETE FROM chunks"); conn.execute("DELETE FROM uploads")
    conn.execute("DELETE FROM signatures"); conn.execute("DELETE FROM pending_uploads")
    conn.commit(); conn.close()
    return {"message": "Book cleared", "chunks_saved": 0}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
