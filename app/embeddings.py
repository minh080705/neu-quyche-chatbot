"""Biến văn bản thành vector số (embedding) bằng Gemini.

Embedding là một dãy số đại diện cho "ý nghĩa" của câu.
Hai câu có nghĩa gần nhau -> hai vector nằm gần nhau.
"""
import time

import numpy as np
from google import genai
from google.genai import errors, types

from app import config

_client = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("Chưa có GEMINI_API_KEY trong file .env")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def embed_texts(texts: list[str], task_type: str, batch_size: int = 50) -> np.ndarray:
    """Trả về ma trận (số câu x số chiều), mỗi hàng đã chuẩn hóa độ dài = 1.

    task_type:
      - "RETRIEVAL_DOCUMENT" khi embed tài liệu
      - "RETRIEVAL_QUERY"    khi embed câu hỏi của người dùng
    """
    client = get_client()
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(5):
            try:
                resp = client.models.embed_content(
                    model=config.EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except errors.APIError as e:
                # Gói miễn phí giới hạn số lượt/phút (429) -> chờ hết phút rồi thử lại
                if e.code != 429 or attempt == 4:
                    raise
                print("  Vượt giới hạn embedding/phút của gói miễn phí, chờ 60s...")
                time.sleep(60)
        vectors.extend(e.values for e in resp.embeddings)

    matrix = np.array(vectors, dtype=np.float32)
    # Chuẩn hóa để tích vô hướng = cosine similarity
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)
