import json
from pathlib import Path
from dataset_docs import DOCUMENTS, QUERIES

def main():
    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)

    (out / "documents.json").write_text(json.dumps(DOCUMENTS, indent=2))
    (out / "queries.json").write_text(json.dumps(QUERIES, indent=2))

    print(f"Saved {len(DOCUMENTS)} documents → data/raw/documents.json")
    print(f"Saved {len(QUERIES)} queries    → data/raw/queries.json")

    topics = {}
    for d in DOCUMENTS:
        topics[d["topic"]] = topics.get(d["topic"], 0) + 1
    print("\nTopic breakdown:")
    for t, c in sorted(topics.items()):
        print(f"  {t}: {c}")

if __name__ == "__main__":
    main()
