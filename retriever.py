import re
from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

HANDBOOK_PATH = Path("campus_handbook.txt")
CHROMA_PATH = Path("./chroma_db")
COLLECTION_NAME = "campus_handbook"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    cleaned = re.sub(r"\r\n", "\n", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_.-]+", text.lower())


class HandbookRetriever:
    def __init__(self, handbook_path: Path = HANDBOOK_PATH):
        raw_text = handbook_path.read_text(encoding="utf-8")
        texts = split_text(raw_text, chunk_size=500, overlap=50)
        self.chunks = [
            {"id": f"chunk_{i}", "text": chunk_text}
            for i, chunk_text in enumerate(texts)
        ]

        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        existing = [c.name for c in chroma_client.list_collections()]
        if COLLECTION_NAME in existing:
            chroma_client.delete_collection(COLLECTION_NAME)
        self.collection = chroma_client.create_collection(name=COLLECTION_NAME)

        ids = [c["id"] for c in self.chunks]
        documents = [c["text"] for c in self.chunks]
        embeddings = self.embedder.encode(documents, show_progress_bar=False).tolist()

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
        )

    def keyword_search(self, query: str, k: int = 3) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked_indices = sorted(
            range(len(scores)), key=lambda idx: scores[idx], reverse=True
        )[:k]
        results = []
        for rank_pos, idx in enumerate(ranked_indices, start=1):
            item = dict(self.chunks[idx])
            item["rank"] = rank_pos
            item["score"] = float(scores[idx])
            results.append(item)
        return results

    def semantic_search(self, query: str, k: int = 3) -> list[dict]:
        query_emb = self.embedder.encode([query], show_progress_bar=False).tolist()
        res = self.collection.query(query_embeddings=query_emb, n_results=k)
        ids = res["ids"][0] if res.get("ids") else []
        docs = res["documents"][0] if res.get("documents") else []
        results = []
        for rank_pos, (cid, doc) in enumerate(zip(ids, docs), start=1):
            results.append({
                "id": cid,
                "text": doc,
                "rank": rank_pos,
            })
        return results

    def hybrid_search(self, query: str, k: int = 3, rrf_k: int = 60) -> list[dict]:
        pool_size = max(k * 3, 10)
        kw_hits = self.keyword_search(query, k=pool_size)
        sem_hits = self.semantic_search(query, k=pool_size)

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, dict] = {}

        for hit in kw_hits:
            cid = hit["id"]
            chunk_map[cid] = {"id": cid, "text": hit["text"]}
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + hit["rank"])

        for hit in sem_hits:
            cid = hit["id"]
            chunk_map[cid] = {"id": cid, "text": hit["text"]}
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + hit["rank"])

        ranked_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )[:k]

        results = []
        for rank_pos, cid in enumerate(ranked_ids, start=1):
            entry = dict(chunk_map[cid])
            entry["rank"] = rank_pos
            entry["rrf_score"] = round(rrf_scores[cid], 6)
            results.append(entry)
        return results


_retriever_instance: HandbookRetriever | None = None


def get_retriever() -> HandbookRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = HandbookRetriever()
    return _retriever_instance


def keyword_search(query: str, k: int = 3) -> list[dict]:
    return get_retriever().keyword_search(query, k=k)


def semantic_search(query: str, k: int = 3) -> list[dict]:
    return get_retriever().semantic_search(query, k=k)


def hybrid_search(query: str, k: int = 3) -> list[dict]:
    return get_retriever().hybrid_search(query, k=k)


if __name__ == "__main__":
    r = get_retriever()
    print(f"Total chunks created: {len(r.chunks)}")
    for sample in r.chunks[:2]:
        print(f"--- {sample['id']} ---")
        print(sample["text"][:200])

    test_queries = [
        ("Q1 Exact", "What is Form F1.3 used for?"),
        ("Q2 Paraphrased", "What happens if I miss an exam because I am sick?"),
        ("Q3 Mixed", "What happens if my attendance is below 75 percent and I get FA?"),
        ("Q4 Factual", "What is the hostel entry time?"),
    ]
    for label, q in test_queries:
        print(f"\n=== {label}: {q} ===")
        print("Keyword:", [x["id"] for x in keyword_search(q, k=3)])
        print("Semantic:", [x["id"] for x in semantic_search(q, k=3)])
        print("Hybrid:", [x["id"] for x in hybrid_search(q, k=3)])
