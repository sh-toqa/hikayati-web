"""حِكَايَتِي بِصَوْتِي — local website.

    uvicorn app:app --port 8000        then open http://localhost:8000

Environment:
    MODEL_REPO   your Hugging Face repo ("user/hikayati-diactc") or a local model folder
    MOCK=1       run without the model (fake results) to work on the pages
    CHECK_LETTERS=1   also check letter sounds (default 0: vowel marks only)
    DIAC_THRESHOLD=3  how sure the model must be before a vowel mark is flagged (higher = fewer flags)
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from checker import DIAC_THRESHOLD, AlignmentError, check_page
from decoding import encode_text, normalize_text, vocab_tokens

ROOT = Path(__file__).parent
SR = 16000
MAX_SECONDS = 90
MOCK = os.environ.get("MOCK") == "1"
CHECK_LETTERS = os.environ.get("CHECK_LETTERS", "0") == "1"
print("checking:", "vowel marks + letter sounds" if CHECK_LETTERS else "vowel marks only",
      f"| DIAC_THRESHOLD={DIAC_THRESHOLD}")

# ── books ────────────────────────────────────────────────────────────────────
BOOKS = {}
for f in sorted((ROOT / "books").glob("*/book.json")):
    b = json.loads(f.read_text(encoding="utf-8"))
    b["_dir"] = f.parent.name
    BOOKS[b["book_id"]] = b

# ── model ────────────────────────────────────────────────────────────────────
if not MOCK:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    MODEL_REPO = os.environ.get("MODEL_REPO", "YOUR_HF_USERNAME/hikayati-diactc")
    token = os.environ.get("HF_TOKEN")                      # optional: `hf auth login` also works
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading model {MODEL_REPO} on {DEVICE} …")
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_REPO, token=token).eval().to(DEVICE)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_REPO, token=token)
    if model.config.vocab_size != len(vocab_tokens):
        raise RuntimeError("decoding.py vocabulary does not match the model")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    def log_probs_for(wave):
        x = feature_extractor(wave, sampling_rate=SR, return_tensors="pt").input_values.to(DEVICE)
        with torch.no_grad():
            logits = model(x).logits[0].float()
        return torch.log_softmax(logits, dim=-1).cpu().numpy()
else:
    print("MOCK=1: no model loaded, results are made up")


def mock_log_probs(page):
    """Fake model output that 'hears' the page with one vowel-mark and one letter mistake (for MOCK=1)."""
    words = normalize_text(page["text"]).split()
    if len(words) > 1:                                   # change the last vowel of word 2
        w = words[1]
        last = {"ُ": "َ", "َ": "ُ", "ِ": "َ"}
        if w[-1] in last:
            words[1] = w[:-1] + last[w[-1]]
    if len(words) > 5:                                   # change one letter of word 6
        w = words[5]
        k = 2 if w.startswith("ال") else 0
        words[5] = w[:k] + ("د" if w[k] != "د" else "ت") + w[k + 1:]
    ids = encode_text(" ".join(words))
    frames = [x for t in ids for x in (t, 0)]
    lp = np.full((len(frames), len(vocab_tokens)), -12.0, dtype=np.float32)
    lp[np.arange(len(frames)), frames] = -0.01
    return lp


def decode_audio(data: bytes) -> np.ndarray:
    """Browser recording (webm/ogg/mp4/wav) -> 16 kHz mono float32, using ffmpeg."""
    try:
        proc = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR),
                               "-f", "f32le", "pipe:1"], input=data, capture_output=True)
    except FileNotFoundError:
        raise HTTPException(500, "ffmpeg is not installed — see README")
    if proc.returncode != 0 or not proc.stdout:
        raise HTTPException(400, "could not read the recording")
    return np.frombuffer(proc.stdout, dtype=np.float32)


# ── web app ──────────────────────────────────────────────────────────────────
app = FastAPI(title="Hikayati Bisawti")


@app.middleware("http")
async def no_cache_for_pages(request, call_next):
    """Always send the latest pages and code: the browser must not keep old copies of html/css/js."""
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/read") or path.startswith("/static/") or path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/books")
def list_books():
    return [{"book_id": b["book_id"], "title": b["title"], "level": b.get("level"),
             "pages": len(b["pages"]), "cover": f"/books/{b['_dir']}/{b['cover_image']}"} for b in BOOKS.values()]


@app.get("/api/books/{book_id}")
def get_book(book_id: str):
    if book_id not in BOOKS:
        raise HTTPException(404, "unknown book")
    b = BOOKS[book_id]
    base = f"/books/{b['_dir']}/"
    return {"book_id": b["book_id"], "title": b["title"], "level": b.get("level"),
            "attribution": b.get("attribution", ""), "cover": base + b["cover_image"],
            "pages": [{"page": p["page"], "text": p["text"], "image": base + p["image"]} for p in b["pages"]]}


@app.post("/api/check")
async def check(audio: UploadFile = File(...), book_id: str = Form(...), page: int = Form(...)):
    book = BOOKS.get(book_id)
    pg = next((p for p in book["pages"] if p["page"] == page), None) if book else None
    if pg is None:
        raise HTTPException(404, "unknown book or page")
    wave = decode_audio(await audio.read())          # processed in memory, never saved
    if len(wave) < SR * 0.5:
        raise HTTPException(400, "too_short")
    if len(wave) > SR * MAX_SECONDS:
        raise HTTPException(413, "too_long")
    lp = mock_log_probs(pg) if MOCK else log_probs_for(wave)
    try:
        return check_page(lp, pg, check_letters=CHECK_LETTERS)
    except AlignmentError:
        raise HTTPException(400, "too_short")


app.mount("/books", StaticFiles(directory=ROOT / "books"), name="books")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def library():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/read")
def reader():
    return FileResponse(ROOT / "static" / "read.html")