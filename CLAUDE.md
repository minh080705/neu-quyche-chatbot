# Bối cảnh dự án (dành cho Claude Code)

## Mục đích
Chatbot RAG + AI Agent trả lời câu hỏi về quy chế học vụ Trường ĐH Kinh tế Quốc dân (NEU).
Đây là dự án portfolio để nộp kèm hồ sơ chương trình "Đào tạo Nhân tài AI thực chiến" (Vingroup/VinUni),
Khóa VI – Đợt 2, **hạn nộp hồ sơ 23:59 ngày 17/12/2026**. Link GitHub của repo này sẽ được dán vào form.

## Người dùng
- Sinh viên năm cuối CNTT, mạnh C#/Unity, đã dùng Python, FastAPI, MySQL, Vue.
- **Mới bắt đầu tìm hiểu AI**: giải thích ngắn gọn, bằng tiếng Việt, khi đụng tới khái niệm mới
  (embedding, chunking, function calling...). Ưu tiên để người dùng hiểu code, vì vòng thi đầu vào có hỏi về RAG.

## Trạng thái hiện tại
- venv đã cài, `.env` đã có key. `gemini-2.5-flash` không còn cho user mới → đổi sang `gemini-3.5-flash-lite`.
- `data/` có QĐ 712/QĐ-ĐHKTQD (03/06/2025), tải từ daotao.neu.edu.vn. Đây là PDF **bản scan**
  → đã thêm `app/ocr.py` (OCR bằng Gemini, cache theo trang ở `ocr_cache/`).
- 14/51 trang bị Gemini chặn (`RECITATION`, trùng nguyên văn Thông tư 08/2021) → OCR dự phòng bằng
  Tesseract. Máy không cài được bằng quyền admin, nên Tesseract được giải nén vào `.tesseract/`
  (gitignore), dữ liệu tiếng Việt ở `tessdata/vie.traineddata` (gitignore).
- Regex chia đoạn nhận cả `**Điều X.**` (OCR in đậm) và `Phụ lục X` (trang 31–51 là phụ lục).

## Việc cần làm tiếp
1. Tạo venv, `pip install -r requirements.txt`.
2. Tạo `.env` từ `.env.example`, điền `GEMINI_API_KEY` (lấy tại https://aistudio.google.com/apikey).
3. Bỏ PDF quy chế vào `data/`, chạy `python -m app.ingest`.
   - Nếu PDF là bản scan (không trích được chữ) → cần thêm bước OCR.
   - Kiểm tra `index/chunks.json`: các đoạn có được gán đúng "Điều X" không.
4. `uvicorn app.main:app --reload`, thử các câu hỏi mẫu trong README.
   - Nếu lỗi tên model → sửa `CHAT_MODEL` / `EMBED_MODEL` trong `.env` theo tên model hiện hành.
5. `git init`, tạo repo public trên GitHub, push. Kiểm tra `.env` KHÔNG bị commit (đã có trong `.gitignore`).
6. (Nếu còn thời gian) thêm ảnh chụp màn hình demo vào README.

## Cấu trúc
- `app/ingest.py`: đọc PDF/TXT → chia theo "Điều" → embedding → lưu `index/`
- `app/ocr.py`: OCR PDF bản scan bằng Gemini, mỗi trang 1 file trong `ocr_cache/`
- `app/embeddings.py`: gọi Gemini embedding, chuẩn hóa vector
- `app/retriever.py`: tìm kiếm cosine similarity bằng NumPy
- `app/agent.py`: Gemini + function calling, 3 tool `search_regulation`, `search_web`, `calculate_gpa`
- `app/web_search.py`: Tavily, chỉ domain chính thống (neu.edu.vn, moet.gov.vn, chinhphu.vn), lọc link 2 lớp.
  Google Search grounding của Gemini bị 429 với key miễn phí nên không dùng.
- `search_web` luôn tra quy chế trước (top-3) rồi mới tra web — ép thứ tự ưu tiên bằng code vì model hay bỏ qua prompt.
- `eval/`: 25 câu hỏi + script đo Hit@k/MRR (`python -m eval.evaluate_retrieval`); hiện Hit@1 92%, Hit@5 100%.
- `tests/`: 12 unit test không gọi API (`python -m pytest`).
- `app/main.py`: FastAPI (`/`, `/chat`, `/reset`)
- `static/index.html`: giao diện chat

## Nguyên tắc
- Không bịa nội dung quy chế; câu trả lời phải dựa trên tài liệu và trích nguồn.
- Không đưa số liệu quy chế "mẫu" tự viết vào `data/`.
- Giữ code đơn giản, dễ đọc cho người mới.
