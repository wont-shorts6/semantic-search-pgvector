import os
import argparse
import psycopg2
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

def search_documents(query, top_k=5, mode="vector", model=None, conn=None):
    own_conn = False
    if model is None:
        model_name = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small")
        model = SentenceTransformer(model_name)
    if conn is None:
        conn = get_db_conn()
        own_conn = True

    q_emb = model.encode(f"query: {query}", normalize_embeddings=True).tolist()
    cur = conn.cursor()

    if mode == "vector":
        cur.execute(
            """
            SELECT d.filename, c.chunk_index, c.content,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s;
            """,
            (q_emb, q_emb, top_k),
        )
    else:
        cur.execute(
            """
            WITH vec AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS r
                FROM chunks
                LIMIT 30
            ),
            fts AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, plainto_tsquery('russian', %s)) DESC) AS r
                FROM chunks
                WHERE tsv @@ plainto_tsquery('russian', %s)
                LIMIT 30
            ),
            combined AS (
                SELECT COALESCE(vec.id, fts.id) AS id,
                       COALESCE(1.0 / (60 + vec.r), 0.0) + COALESCE(1.0 / (60 + fts.r), 0.0) AS rrf_score
                FROM vec
                FULL OUTER JOIN fts ON vec.id = fts.id
            )
            SELECT d.filename, c.chunk_index, c.content, combined.rrf_score AS score
            FROM combined
            JOIN chunks c ON combined.id = c.id
            JOIN documents d ON c.document_id = d.id
            ORDER BY combined.rrf_score DESC
            LIMIT %s;
            """,
            (q_emb, query, query, top_k),
        )

    rows = cur.fetchall()
    cur.close()
    if own_conn:
        conn.close()
    return rows

def main():
    parser = argparse.ArgumentParser(description="Семантический и гибридный поиск по документам")
    parser.add_argument("--query", "-q", required=True, help="Поисковый запрос")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Количество результатов")
    parser.add_argument("--mode", choices=["vector", "hybrid"], default="vector", help="Режим поиска")
    args = parser.parse_args()

    results = search_documents(args.query, top_k=args.top_k, mode=args.mode)
    print(f"\nЗапрос: «{args.query}» | Режим: {args.mode} | Топ-{args.top_k}\n" + "=" * 75)
    for rank, (fname, chunk_idx, content, score) in enumerate(results, 1):
        snippet = content[:260] + ("..." if len(content) > 260 else "")
        print(f"{rank}. [{fname} | чанк #{chunk_idx} | score={score:.4f}]")
        print(f"   {snippet}\n")

if __name__ == "__main__":
    main()
