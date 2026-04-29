import json
from pathlib import Path
from rank_bm25 import BM25Okapi

def load_data():
    docs = json.loads(Path("data/raw/documents.json").read_text())
    queries = json.loads(Path("data/raw/queries.json").read_text())
    return docs, queries

def tokenize(text: str) -> list[str]:
    return text.lower().split()

def build_index(docs: list[dict]) -> BM25Okapi:
    corpus = [tokenize(d["title"] + " " + d["text"]) for d in docs]
    return BM25Okapi(corpus)  # default k1=1.5, b=0.75

def retrieve(bm25: BM25Okapi, query: str, docs: list[dict], top_k: int = 5) -> list[dict]:
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [{"score": round(float(s), 4), "id": d["id"], "title": d["title"]} for s, d in ranked[:top_k]]

def evaluate(results: list[dict], relevant_ids: list[int]) -> dict:
    retrieved_ids = [r["id"] for r in results]
    hits = [i for i in retrieved_ids if i in relevant_ids]
    precision = len(hits) / len(retrieved_ids) if retrieved_ids else 0
    recall = len(hits) / len(relevant_ids) if relevant_ids else 0
    return {"precision@5": round(precision, 3), "recall@5": round(recall, 3)}

def main():
    docs, queries = load_data()
    bm25 = build_index(docs)
    print(f"Index built: {len(docs)} documents\n{'='*55}")

    total_p, total_r = 0, 0
    for q in queries:
        results = retrieve(bm25, q["text"], docs)
        metrics = evaluate(results, q["relevant_doc_ids"])
        total_p += metrics["precision@5"]
        total_r += metrics["recall@5"]

        print(f"\nQuery {q['id']}: \"{q['text']}\"")
        print(f"  Expected: {q['relevant_doc_ids']}")
        for r in results:
            marker = "✓" if r["id"] in q["relevant_doc_ids"] else " "
            print(f"  [{marker}] doc {r['id']:02d} (score={r['score']:.4f}) {r['title']}")
        print(f"  → precision@5={metrics['precision@5']}  recall@5={metrics['recall@5']}")

    n = len(queries)
    print(f"\n{'='*55}")
    print(f"Mean precision@5: {total_p/n:.3f}")
    print(f"Mean recall@5:    {total_r/n:.3f}")

if __name__ == "__main__":
    main()
