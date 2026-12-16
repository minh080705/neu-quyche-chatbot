"""Bước 2 của RAG: tìm những đoạn quy chế liên quan nhất tới câu hỏi."""
import json

import numpy as np

from app import config
from app.embeddings import embed_texts


class Retriever:
    def __init__(self):
        vectors_path = config.INDEX_DIR / "vectors.npy"
        chunks_path = config.INDEX_DIR / "chunks.json"
        if not vectors_path.exists():
            raise RuntimeError("Chưa có chỉ mục. Hãy chạy: python -m app.ingest")
        self.vectors = np.load(vectors_path)
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    def search(self, query: str, top_k: int = config.TOP_K) -> list[dict]:
        q = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        # Vector đã chuẩn hóa nên tích vô hướng chính là độ giống nhau (cosine)
        scores = self.vectors @ q
        best = np.argsort(-scores)[:top_k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in best]
