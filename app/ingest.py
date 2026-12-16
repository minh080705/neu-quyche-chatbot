"""Bước 1 của RAG: đọc tài liệu -> chia nhỏ -> embed -> lưu chỉ mục.

Chạy:  python -m app.ingest
"""
import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from app import config
from app.embeddings import embed_texts
from app.ocr import ocr_pdf

# Văn bản quy chế ở Việt Nam thường chia theo "Điều 1.", "Điều 2. ..."; cuối văn bản có "Phụ lục 1: ..."
# [*#]* cho phép tiêu đề bị OCR in đậm/Markdown, ví dụ "**Điều 13.**"
ARTICLE_PATTERN = re.compile(
    r"(?m)^[ \t]*[*#]*[ \t]*(Điều[ \t]+\d+[a-z]?(?=[ \t]*[\.:])|Phụ lục[ \t]+\d+[A-Z]?\b)")


def read_documents(data_dir: Path) -> list[dict]:
    """Đọc mọi file .pdf, .txt, .md trong thư mục data. Trả về danh sách trang."""
    pages = []
    for path in sorted(data_dir.iterdir()):
        if path.name.lower() == "readme.md":  # file hướng dẫn, không phải tài liệu
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            texts = [page.extract_text() or "" for page in reader.pages]
            if not any(t.strip() for t in texts):
                # Không trích được chữ nào -> PDF bản scan -> cần OCR
                print(f"{path.name} là bản scan -> lấy chữ bằng OCR (dùng lại ocr_cache/ nếu đã có)")
                texts = ocr_pdf(path)
            for i, text in enumerate(texts, start=1):
                if text.strip():
                    pages.append({"source": path.name, "page": i, "text": text})
        elif suffix in (".txt", ".md"):
            pages.append({"source": path.name, "page": None,
                          "text": path.read_text(encoding="utf-8")})
    return pages


def split_long(text: str, size: int, overlap: int) -> list[str]:
    """Cắt đoạn dài thành các mảnh nhỏ có phần chồng lấn để không mất ngữ cảnh."""
    if not 0 <= overlap < size:  # overlap >= size thì `start` không bao giờ tiến lên -> lặp vô hạn
        raise ValueError(f"Cần 0 <= CHUNK_OVERLAP < CHUNK_SIZE (đang là {overlap} và {size})")
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = start + size
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return pieces


def make_chunks(pages: list[dict]) -> list[dict]:
    """Chia theo từng Điều; Điều nào quá dài thì cắt tiếp theo độ dài.

    Mỗi chunk nhớ lại: thuộc file nào, trang nào, Điều mấy -> để trích dẫn nguồn.
    """
    chunks = []
    current_article, current_source = None, None
    for page in pages:
        if page["source"] != current_source:  # sang file mới -> không mang "Điều" của file cũ sang
            current_article, current_source = None, page["source"]
        text = re.sub(r"[ \t]+", " ", page["text"])
        # Tách trang thành các phần, mỗi phần bắt đầu bằng "Điều X"
        positions = [m.start() for m in ARTICLE_PATTERN.finditer(text)]
        boundaries = [0] + positions + [len(text)]
        for a, b in zip(boundaries, boundaries[1:]):
            part = text[a:b].strip()
            if not part:
                continue
            match = ARTICLE_PATTERN.match(part)
            if match:
                current_article = match.group(1)
            for piece in split_long(part, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                chunks.append({
                    "source": page["source"],
                    "page": page["page"],
                    "article": current_article,
                    "text": piece,
                })
    return chunks


def main():
    config.DATA_DIR.mkdir(exist_ok=True)
    pages = read_documents(config.DATA_DIR)
    if not pages:
        print("Thư mục data/ chưa có tài liệu. Hãy bỏ file PDF quy chế vào đó.")
        return

    chunks = make_chunks(pages)
    print(f"Đã đọc {len(pages)} trang, chia thành {len(chunks)} đoạn. Đang tạo embedding...")

    vectors = embed_texts([c["text"] for c in chunks], task_type="RETRIEVAL_DOCUMENT")

    config.INDEX_DIR.mkdir(exist_ok=True)
    np.save(config.INDEX_DIR / "vectors.npy", vectors)
    (config.INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Xong! Đã lưu chỉ mục vào {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
