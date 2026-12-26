import csv, subprocess, sys, os
from dotenv import load_dotenv
load_dotenv()
from sentence_transformers import SentenceTransformer
from search import search_documents, get_db_conn

def load_eval_set(path="eval.csv"):
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))

def evaluate(items, model, conn, mode="vector", top_k=3):
    hits, mrr = 0, 0.0
    for item in items:
        results = search_documents(item["question"], top_k=top_k, mode=mode, model=model, conn=conn)
        found_rank = None
        for rank, (fname, _, content, _) in enumerate(results, 1):
            if fname == item["expected_doc"] and item["expected_answer"].lower() in content.lower():
                found_rank = rank
                break
            elif fname == item["expected_doc"] and found_rank is None:
                found_rank = rank
        if found_rank is not None:
            hits += 1
            mrr += 1.0 / found_rank
    return (hits / len(items)) * 100.0, mrr / len(items)

def check_hnsw_explain(model, conn):
    q_emb = model.encode("query: Температура поверхности Солнца", normalize_embeddings=True).tolist()
    cur = conn.cursor()
    cur.execute("SET enable_seqscan = off;")
    cur.execute("EXPLAIN ANALYZE SELECT id, document_id FROM chunks ORDER BY embedding <=> %s::vector LIMIT 5;", (q_emb,))
    plan = "\n".join(r[0] for r in cur.fetchall())
    cur.execute("SET enable_seqscan = on;")
    cur.close()
    return plan

def main():
    items = load_eval_set("eval.csv")
    model = SentenceTransformer(os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small"))
    summary = []
    for chunk_size in (300, 800):
        print(f"\n--- Переиндексация с chunk_size={chunk_size} ---")
        subprocess.run([sys.executable, "ingest.py", "--reset", "--chunk-size", str(chunk_size)], check=True)
        conn = get_db_conn()
        for mode in ["vector", "hybrid"]:
            hit3, mrr = evaluate(items, model, conn, mode=mode, top_k=3)
            summary.append((chunk_size, mode, hit3, mrr))
        conn.close()

    print("\n" + "=" * 60)
    print(f"{'Chunk Size':<12} | {'Mode':<10} | {'Hit@3 (%)':<12} | {'MRR':<10}")
    print("-" * 60)
    for cs, mode, hit3, mrr in summary:
        print(f"{cs:<12} | {mode:<10} | {hit3:<12.1f} | {mrr:<10.4f}")
    print("=" * 60)

    conn = get_db_conn()
    print("\n--- Проверка использования индекса HNSW (EXPLAIN ANALYZE) ---")
    print(check_hnsw_explain(model, conn))
    conn.close()

if __name__ == "__main__":
    main()
