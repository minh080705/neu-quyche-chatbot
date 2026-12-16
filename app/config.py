"""Cấu hình chung, đọc từ file .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"          # Nơi bỏ file PDF / TXT quy chế
INDEX_DIR = ROOT_DIR / "index"        # Nơi lưu "chỉ mục" sau khi xử lý tài liệu
OCR_CACHE_DIR = ROOT_DIR / "ocr_cache"  # Chữ đã OCR từ PDF bản scan (mỗi trang 1 file)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Không bắt buộc: thiếu key thì chatbot vẫn chạy, chỉ tắt tính năng tra cứu web
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Tên model có thể thay đổi theo thời gian -> để trong .env cho dễ sửa
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
# Model dùng để OCR PDF bản scan (nếu quá tải sẽ tự chuyển sang CHAT_MODEL)
OCR_MODEL = os.getenv("OCR_MODEL", "gemini-3.5-flash")

# Chia tài liệu: mỗi đoạn tối đa bao nhiêu ký tự
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Khi tìm kiếm, lấy bao nhiêu đoạn liên quan nhất
TOP_K = int(os.getenv("TOP_K", "5"))
