import os
import hashlib
import pandas as pd
import pdfplumber
import fitz  # from PyMuPDF
from langdetect import detect_langs
from pymongo import MongoClient
from datetime import datetime
import re
import unicodedata
import ftfy

client = MongoClient("mongodb://localhost:27017/")
db = client["multilingual_db"]
collection = db["texts"]
collection.create_index([("hash", 1)], unique=True)

def normalize_text(s):
    if not s:
        return ""
    s = ftfy.fix_text(s)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def text_hash(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def detect_language(text):
    try:
        langs = detect_langs(text)
        top = langs[0]
        return top.lang, top.prob
    except:
        return None, 0.0

def read_csv_excel(path):
    if path.endswith(".csv"):
        df = pd.read_csv(path, encoding="utf-8", dtype=str, on_bad_lines="skip")
    else:
        df = pd.read_excel(path, dtype=str)
    texts = []
    for _, row in df.iterrows():
        row_text = " ".join(str(v) for v in row.values if pd.notna(v))
        texts.append(row_text)
    return texts

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [f.read()]

def read_pdf(path):
    texts = []
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    texts.append(t)
    except Exception:
        doc = fitz.open(path)
        for page in doc:
            texts.append(page.get_text())
    return texts

def process_and_store(file_path, source_type, text):
    norm = normalize_text(text)
    if not norm:
        return
    lang, conf = detect_language(norm)
    h = text_hash(norm)
    doc = {
        "filename": os.path.basename(file_path),
        "source_type": source_type,
        "text": norm,
        "language": lang,
        "confidence": conf,
        "hash": h,
        "inserted_at": datetime.utcnow()
    }
    try:
        collection.update_one({"hash": h}, {"$setOnInsert": doc}, upsert=True)
        print(f"✅ Inserted from: {file_path}")
    except Exception:
        print(f"⚠️ Duplicate skipped: {file_path}")

def process_file(path):
    if path.endswith(".csv") or path.endswith(".xlsx"):
        texts = read_csv_excel(path)
        for t in texts:
            process_and_store(path, "excel/csv", t)
    elif path.endswith(".txt"):
        texts = read_txt(path)
        for t in texts:
            process_and_store(path, "txt", t)
    elif path.endswith(".pdf"):
        texts = read_pdf(path)
        for t in texts:
            process_and_store(path, "pdf", t)
    else:
        print(f"❌ Unsupported file: {path}")

def main():
    data_dir = "data"
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if os.path.isfile(fpath):
            process_file(fpath)

if __name__ == "__main__":
    main()
