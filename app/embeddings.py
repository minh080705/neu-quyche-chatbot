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
    if not texts:
        raise ValueError("Không có văn bản nào để tạo embedding")
    vectors = []
    for i in range(0, len(texts), batch_size):
        resp = _embed_with_retry(texts[i:i + batch_size], task_type)
        vectors.extend(e.values for e in resp.embeddings)

    matrix = np.array(vectors, dtype=np.float32)
    # Chuẩn hóa để tích vô hướng = cosine similarity
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def _embed_with_retry(batch: list[str], task_type: str, attempts: int = 5):
    """Gọi API embedding, tự thử lại khi gặp lỗi tạm thời."""
    client = get_client()  # lấy ngoài try: thiếu API key thì báo lỗi ngay, không thử lại
    for attempt in range(attempts):
        try:
            return client.models.embed_content(
                model=config.EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
        except errors.APIError as e:
            if e.code == 429:    # gói miễn phí giới hạn số lượt/phút -> chờ hết phút
                wait = 60
                print("  Vượt giới hạn embedding/phút của gói miễn phí, chờ 60s...")
            elif e.code >= 500:  # máy chủ Google lỗi tạm thời / quá tải
                wait = 3 * (attempt + 1)
            else:                # lỗi do mình (sai key, sai tên model...) -> thử lại cũng vô ích
                raise
        except Exception:        # lỗi mạng (mất kết nối, timeout...)
            wait = 3 * (attempt + 1)
        if attempt == attempts - 1:
            raise RuntimeError("Không gọi được API embedding sau nhiều lần thử")
        time.sleep(wait)
