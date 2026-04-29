import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast, ~80MB

def main():
    docs = json.loads(Path("data/raw/documents.json").read_text())

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    texts = [d["title"] + ". " + d["text"] for d in docs]
    print(f"Encoding {len(texts)} documents...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    out = Path("data/raw")
    np.save(out / "doc_embeddings.npy", embeddings)
    print(f"Saved embeddings: shape={embeddings.shape} → data/raw/doc_embeddings.npy")
    print(f"Each vector: {embeddings.shape[1]} dimensions, L2-normalized for cosine similarity")

if __name__ == "__main__":
    main()
