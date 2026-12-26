import os
import re
import hashlib
import argparse
import psycopg2
from psycopg2.extras import execute_values
from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv

load_dotenv()

from sentence_transformers import SentenceTransformer

def get_db_conn():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "semantic_db"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "password123"),
    )

def extract_text(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        doc = Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs)
    elif ext in (".md", ".txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    return ""

def clean_text(text):
    text = re.sub(r"={2,}\s*(.*?)\s*={2,}", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def chunk_text(text, chunk_size=800, overlap_ratio=0.15):
    step = max(1, int(chunk_size * (1 - overlap_ratio)))
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) >= 50:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks

def file_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description="Индексация документов в pgvector")
    parser.add_argument("--docs-dir", default="documents", help="Папка с документами")
    parser.add_argument("--chunk-size", type=int, default=800, help="Размер чанка в символах")
    parser.add_argument("--reset", action="store_true", help="Очистить таблицы перед загрузкой")
    args = parser.parse_args()

    model_name = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small")
    print(f"Загрузка модели {model_name}...")
    model = SentenceTransformer(model_name)

    conn = get_db_conn()
    cur = conn.cursor()

    if args.reset:
        cur.execute("TRUNCATE TABLE chunks, documents RESTART IDENTITY CASCADE;")
        conn.commit()
        print("Таблицы очищены.")

    files = sorted(os.listdir(args.docs_dir))
    total_chunks = 0

    for fname in files:
        fpath = os.path.join(args.docs_dir, fname)
        if not os.path.isfile(fpath):
            continue
        ext = os.path.splitext(fname)[1].lower().lstrip(".")
        if ext not in ("pdf", "docx", "md"):
            continue

        fhash = file_sha256(fpath)
        cur.execute("SELECT id FROM documents WHERE file_hash = %s;", (fhash,))
        if cur.fetchone():
            print(f"[ПРОПУСК] {fname} уже проиндексирован.")
            continue

        raw_text = extract_text(fpath)
        cleaned = clean_text(raw_text)
        chunks = chunk_text(cleaned, chunk_size=args.chunk_size, overlap_ratio=0.15)

        passages = [f"passage: {c}" for c in chunks]
        embeddings = model.encode(passages, normalize_embeddings=True, show_progress_bar=False)

        cur.execute(
            "INSERT INTO documents (filename, file_type, file_hash) VALUES (%s, %s, %s) RETURNING id;",
            (fname, ext, fhash),
        )
        doc_id = cur.fetchone()[0]

        rows = [
            (doc_id, idx, chunk, chunk, emb.tolist())
            for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ]
        execute_values(
            cur,
            """
            INSERT INTO chunks (document_id, chunk_index, content, tsv, embedding)
            VALUES %s
            """,
            rows,
            template="(%s, %s, %s, to_tsvector('russian', %s), %s::vector)",
        )
        conn.commit()
        total_chunks += len(chunks)
        print(f"[OK] {fname}: {len(chunks)} чанков добавлено.")

    cur.close()
    conn.close()
    print(f"\nИндексация завершена! Всего добавлено чанков: {total_chunks}")

if __name__ == "__main__":
    main()
