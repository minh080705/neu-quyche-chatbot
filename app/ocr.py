"""OCR: đọc chữ từ PDF bản scan.

PDF bản scan chỉ chứa ẢNH chụp trang giấy, nên pypdf không trích được chữ nào.
OCR (Optical Character Recognition) = nhận dạng chữ trong ảnh.

Cách làm (2 lớp):
  1. Gemini (model đa phương thức, "nhìn" được PDF) chép lại chữ -> chất lượng tốt.
  2. Một số trang Gemini từ chối trả lời (finish_reason = RECITATION: bộ lọc của Google
     chặn việc chép nguyên văn văn bản đã có trên mạng, ví dụ đoạn trùng Thông tư của Bộ).
     Khi đó dùng Tesseract - công cụ OCR mã nguồn mở chạy ngay trên máy.

Kết quả mỗi trang được lưu vào ocr_cache/ -> lần sau chạy ingest không phải OCR lại.
"""
import io
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from google.genai import errors, types
from pypdf import PdfReader, PdfWriter

from app import config
from app.embeddings import get_client

OCR_PROMPT = """Chép lại NGUYÊN VĂN toàn bộ chữ tiếng Việt trên trang văn bản này.
- Giữ đúng thứ tự, xuống dòng như bản gốc.
- Mỗi tiêu đề "Chương ...", "Điều X. ..." phải nằm ở đầu một dòng riêng.
- Bảng: chép dạng bảng Markdown.
- Bỏ qua con dấu, chữ ký, số trang.
- Không thêm bình luận, không tóm tắt, không sửa nội dung.
Nếu trang không có chữ, trả về chuỗi rỗng."""


# ---- Lớp 1: Gemini -----------------------------------------------------------
def _page_as_pdf(reader: PdfReader, index: int) -> bytes:
    """Tách 1 trang ra thành một file PDF nhỏ (dạng bytes) để gửi cho Gemini."""
    writer = PdfWriter()
    writer.add_page(reader.pages[index])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _ocr_gemini(pdf_bytes: bytes) -> str | None:
    """Trả về chữ của trang, hoặc None nếu Gemini không chép trọn được trang
    (từ chối vì RECITATION, bị chặn, hoặc bị cắt giữa chừng)."""
    models = list(dict.fromkeys([config.OCR_MODEL, config.CHAT_MODEL]))
    client = get_client()  # lấy ngoài try: thiếu API key thì báo lỗi ngay, không thử lại
    attempts = 6
    for attempt in range(attempts):
        model = models[attempt % len(models)]
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                    OCR_PROMPT,
                ],
                config=types.GenerateContentConfig(temperature=0),
            )
        except errors.APIError as e:
            if e.code != 429 and e.code < 500:  # lỗi khác (sai key, sai model...) -> dừng luôn
                raise
            reason = f"lỗi {e.code}"
        except Exception as e:  # lỗi mạng tạm thời (mất kết nối, timeout...)
            reason = type(e).__name__
        else:
            finish = resp.candidates[0].finish_reason if resp.candidates else None
            if finish not in (None, types.FinishReason.STOP):
                # RECITATION, SAFETY, MAX_TOKENS...: chữ thiếu hoặc rỗng -> KHÔNG được coi là kết quả
                print(f"    Gemini dừng vì {finish}")
                return None
            return (resp.text or "").strip()
        if attempt == attempts - 1:
            break
        wait = 5 * (attempt + 1)
        print(f"    {model}: {reason}, chờ {wait}s rồi thử lại...")
        time.sleep(wait)
    raise RuntimeError("Gemini OCR thất bại sau nhiều lần thử")


# ---- Lớp 2: Tesseract (chạy trên máy) ---------------------------------------
def _find_tesseract() -> str | None:
    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        str(config.ROOT_DIR / ".tesseract" / "tesseract.exe"),  # bản giải nén, không cần cài
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


def _page_image(reader: PdfReader, index: int) -> bytes | None:
    """Lấy ảnh scan JPEG nằm bên trong trang PDF; None nếu trang không có ảnh JPEG."""
    resources = reader.pages[index].get("/Resources") or {}
    xobjects = resources.get("/XObject") or {}
    images = [x.get_object() for x in xobjects.values()]
    # Chỉ lấy ảnh nén JPEG (DCTDecode): dữ liệu thô của nó chính là một file .jpg hợp lệ
    jpegs = [o for o in images if o.get("/Subtype") == "/Image" and "/DCTDecode" in str(o.get("/Filter"))]
    if not jpegs:
        return None
    return max(jpegs, key=lambda o: len(o._data))._data  # ảnh lớn nhất = ảnh cả trang


def _ocr_tesseract(image: bytes | None) -> str | None:
    exe = _find_tesseract()
    if not exe or image is None:
        return None
    env = dict(os.environ)
    if (config.ROOT_DIR / "tessdata" / "vie.traineddata").exists():
        env["TESSDATA_PREFIX"] = str(config.ROOT_DIR / "tessdata")
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "page.jpg"
        img.write_bytes(image)
        try:
            out = subprocess.run([exe, str(img), "stdout", "-l", "vie"],
                                 capture_output=True, env=env, timeout=180)
        except subprocess.TimeoutExpired:
            print("    Tesseract chạy quá 3 phút, bỏ qua trang này")
            return None
    if out.returncode != 0:
        print("    Tesseract lỗi:", out.stderr.decode("utf-8", "ignore")[:200])
        return None
    return out.stdout.decode("utf-8").strip()


# ---- Ghép lại ----------------------------------------------------------------
def ocr_pdf(path: Path) -> list[str]:
    """Trả về danh sách văn bản, mỗi phần tử là 1 trang (theo thứ tự trang)."""
    reader = PdfReader(str(path))
    cache_dir = config.OCR_CACHE_DIR / path.stem
    cache_dir.mkdir(parents=True, exist_ok=True)

    texts, missing = [], []
    for i in range(len(reader.pages)):
        cache_file = cache_dir / f"page_{i + 1:03d}.txt"
        if cache_file.exists():
            texts.append(cache_file.read_text(encoding="utf-8"))
            continue
        print(f"  OCR {path.name} trang {i + 1}/{len(reader.pages)}")
        text = _ocr_gemini(_page_as_pdf(reader, i))
        if text is None:
            print("    Gemini từ chối (RECITATION) -> thử Tesseract")
            text = _ocr_tesseract(_page_image(reader, i))
        if text is None:  # không có Tesseract -> bỏ trống, KHÔNG lưu cache để lần sau thử lại
            missing.append(i + 1)
            texts.append("")
            continue
        cache_file.write_text(text, encoding="utf-8")
        texts.append(text)

    if missing:
        print(f"  CHÚ Ý: chưa OCR được các trang {missing}. Cài Tesseract (kèm tiếng Việt)"
              " rồi chạy lại ingest để bổ sung.")
    return texts
