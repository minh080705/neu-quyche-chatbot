# Trợ lý quy chế học vụ NEU (RAG + AI Agent)

Chatbot trả lời câu hỏi của sinh viên về quy chế học vụ Trường Đại học Kinh tế Quốc dân. Câu trả lời dựa trên văn bản quy chế thật và **trích dẫn nguồn** (Điều mấy, trang mấy) để sinh viên tự kiểm tra lại.

**Công nghệ:** Python · FastAPI · Google Gemini (LLM + embedding) · NumPy (vector search) · Tavily (tra cứu web) · HTML/JS

## Demo

![Giao diện chatbot: trả lời từ quy chế (Điều 15) và từ website chính thống (học phí)](docs/demo.jpg)

- **Câu 1** – thông tin có trong quy chế → agent gọi `search_regulation`, trích nguồn *Điều 15, trang 14*.
- **Câu 2** – học phí không có trong quy chế → agent tự chuyển sang `search_web`, trả lời kèm link chinhphu.vn / neu.edu.vn.

## Vì sao cần RAG?

Nếu hỏi thẳng một LLM "NEU yêu cầu bao nhiêu tín chỉ để tốt nghiệp?", model có thể **bịa** ra một con số nghe rất hợp lý. **RAG (Retrieval-Augmented Generation)** khắc phục việc này: trước khi trả lời, hệ thống tìm đoạn quy chế liên quan, rồi yêu cầu model chỉ trả lời dựa trên đoạn đó.

```
                 ┌──────────── (1) Chuẩn bị, chạy 1 lần ────────────┐
 PDF quy chế ──► chia theo "Điều" ──► embedding (vector) ──► lưu chỉ mục
                 └───────────────────────────────────────────────────┘

 Câu hỏi ──► Agent (Gemini) ──tự chọn công cụ──┬─► search_regulation ──► top 5 đoạn quy chế giống nhất
                    │                           ├─► search_web ──► quy chế top 3 + web chính thống (Tavily)
                    │                           └─► calculate_gpa ──► tính điểm trung bình
                    │                                              │
                    └──────────── trả lời + trích nguồn ◄──────────┘
```

## Kiến trúc

| File | Vai trò |
|---|---|
| `app/ingest.py` | Đọc PDF/TXT, **chia nhỏ theo từng "Điều"** (Điều nào dài thì cắt tiếp, có phần chồng lấn), tạo embedding, lưu chỉ mục |
| `app/ocr.py` | PDF quy chế là **bản scan** (chỉ có ảnh) → dùng Gemini đọc chữ từng trang (OCR), lưu vào `ocr_cache/` để không phải OCR lại |
| `app/embeddings.py` | Gọi Gemini để biến văn bản thành vector, chuẩn hóa vector |
| `app/retriever.py` | Tìm kiếm ngữ nghĩa bằng cosine similarity (NumPy) |
| `app/agent.py` | AI Agent với 3 công cụ: `search_regulation` (RAG), `search_web` (tra cứu web chính thống) và `calculate_gpa` (tính điểm TB theo tín chỉ). Model **tự quyết định** gọi công cụ nào |
| `app/web_search.py` | Tìm kiếm bằng Tavily, **chỉ trên domain chính thống** (`neu.edu.vn`, `moet.gov.vn`, `chinhphu.vn`), lọc lại link một lần nữa phía code |
| `app/main.py` | REST API FastAPI: `POST /chat`, `POST /reset` |
| `static/index.html` | Giao diện chat |

Một số quyết định thiết kế:
- **Chia theo "Điều"** thay vì cắt đều theo số ký tự, để mỗi đoạn giữ trọn ý và trích dẫn được chính xác.
- **Chống bịa (hallucination):** system prompt bắt model chỉ dùng nội dung tìm được, ghi nguồn, và nói rõ "không tìm thấy" khi tài liệu không có thông tin.
- **OCR bằng chính LLM:** văn bản gốc (QĐ 712/QĐ-ĐHKTQD ngày 03/06/2025) là PDF scan 51 trang. Thay vì cài Tesseract, mỗi trang được gửi cho Gemini để chép lại nguyên văn, giữ số trang để trích nguồn.
- **Không dùng vector database** vì một bộ quy chế chỉ có vài trăm đoạn, NumPy là đủ nhanh và dễ hiểu. Khi dữ liệu lớn hơn có thể thay bằng ChromaDB hoặc FAISS.

## Cài đặt và chạy

Yêu cầu: Python 3.10 trở lên.

```bash
# 1. Cài thư viện
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Tạo file .env từ mẫu rồi điền GEMINI_API_KEY
#    (lấy key miễn phí tại https://aistudio.google.com/apikey)
#    Không bắt buộc: điền TAVILY_API_KEY để bật tra cứu web (xem mục "Tra cứu web")
copy .env.example .env            # macOS/Linux: cp .env.example .env

# 3. Tạo chỉ mục. Repo đã kèm sẵn chữ OCR trong ocr_cache/ nên KHÔNG phải OCR lại
#    và KHÔNG cần cài Tesseract. Mất ~1-2 phút vì gói miễn phí giới hạn 100 lượt embedding/phút.
python -m app.ingest

# (Không bắt buộc) kiểm tra
python -m pytest                  # 23 test, không gọi API
python -m eval.evaluate_retrieval # đo độ chính xác phần tìm kiếm

# 4. Chạy server
uvicorn app.main:app --reload
```

Mở http://127.0.0.1:8000 để chat, hoặc http://127.0.0.1:8000/docs để thử API.

> Nếu gặp lỗi tên model không tồn tại, vào Google AI Studio xem tên model hiện hành rồi sửa `CHAT_MODEL` / `EMBED_MODEL` trong `.env`.

## OCR cho PDF bản scan

Văn bản quy chế gốc là PDF scan (chỉ có ảnh). `app/ocr.py` xử lý theo 2 lớp:

1. **Gemini** đọc từng trang (chất lượng tốt, giữ cấu trúc "Điều X").
2. Với trang Gemini từ chối (`finish_reason = RECITATION` – bộ lọc chặn chép nguyên văn văn bản
   đã có trên mạng, ví dụ đoạn trùng Thông tư 08/2021 của Bộ GD&ĐT), dùng **Tesseract** chạy trên máy.

Cài Tesseract (chỉ cần khi OCR tài liệu mới):

```powershell
winget install --id UB-Mannheim.TesseractOCR -e
mkdir tessdata
curl.exe -L -o tessdata/vie.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/vie.traineddata
```

## Đánh giá phần tìm kiếm (retrieval)

`eval/questions.json` gồm **25 câu hỏi** viết theo cách sinh viên hay hỏi (diễn đạt khác văn bản gốc),
mỗi câu ghi sẵn Điều/Phụ lục chứa câu trả lời. Script chỉ đo phần tìm kiếm, không gọi LLM:

```bash
python -m eval.evaluate_retrieval      # in bảng kết quả, lưu vào eval/results.md
```

| Chỉ số | Kết quả | Ý nghĩa |
|---|---|---|
| Hit@1 | **92%** | Đoạn đứng đầu đã đúng Điều |
| Hit@3 | **100%** | Đoạn đúng luôn nằm trong top-3 |
| Hit@5 | **100%** | Agent luôn nhận được đoạn đúng (lấy top-5) |
| MRR | **0.95** | Đoạn đúng gần như luôn ở vị trí 1 |

Phân tích:
- 2 câu không đứng đầu ("1 tín chỉ bao nhiêu giờ", "chương trình bao nhiêu tín chỉ") bị **Phụ lục 4**
  (quy đổi ECTS, cũng nói nhiều về tín chỉ và giờ học) chen lên, đáp án đúng nằm ở vị trí 2–3.
- Ban đầu câu IELTS bị tính sai vì bộ đáp án thiếu Điều 19 ("Chuẩn đầu ra về ngoại ngữ") — lỗi của
  **người gán nhãn**, không phải của retriever. Bài học: bộ đáp án cũng cần được kiểm tra.
- **Thí nghiệm không thành công (đã hoàn tác):** gắn tiêu đề Điều vào đầu các đoạn bị tách khỏi tiêu đề
  (Điều dài hoặc kéo sang trang sau). Kết quả: Hit@1 và MRR không đổi, Hit@3 **giảm** 100% → 96%,
  nên giữ cách chia đoạn cũ cho đơn giản.
- Vì Hit@5 đã 100% nên **chưa cần** hybrid search (BM25). Nếu thêm nhiều văn bản, cần mở rộng bộ câu hỏi và đo lại.

**Hạn chế của phép đo:** 25 câu là ít, và người viết câu hỏi đã đọc văn bản nên kết quả có thể lạc quan hơn
câu hỏi thật của sinh viên. Phép đo này chưa đánh giá chất lượng câu trả lời cuối cùng của LLM.

## Tra cứu web (không bắt buộc)

Quy chế đào tạo không có học phí, học bổng, lịch thi... Khi đó agent gọi `search_web`:

- **Thứ tự ưu tiên nguồn:** quy chế (đã kiểm chứng) → website chính thống → "không tìm thấy".
- **Lọc nguồn 2 lớp:** Tavily chỉ tìm trong danh sách domain tin cậy, code kiểm tra lại từng link.
- Câu trả lời từ web luôn kèm link và nhắc sinh viên kiểm tra lại.

Bật tính năng: lấy key miễn phí tại https://app.tavily.com rồi điền `TAVILY_API_KEY` trong `.env`.
Không có key thì chatbot vẫn chạy bình thường, chỉ tắt phần tra cứu web.

## Câu hỏi mẫu

- Điều kiện để được xét tốt nghiệp là gì?
- Sinh viên bị cảnh báo học tập khi nào?
- Tôi học 3 môn: 3.5 (3 tín chỉ), 4.0 (2 tín chỉ), 2.5 (3 tín chỉ), điểm trung bình là bao nhiêu?
- Học phí năm học này của NEU là bao nhiêu? *(cần tra cứu web)*

## Kiểm thử

```bash
python -m pytest     # 23 test, không gọi API (agent được giả lập), chạy ~2 giây
```

Kiểm tra các phần logic dễ sai: nhận dạng tiêu đề "Điều"/"Phụ lục" (kể cả khi OCR in đậm, và không nhận
nhầm câu dẫn chiếu "theo Điều 5..."), cắt đoạn có chồng lấn, mang "Điều" sang trang sau, tính GPA,
lọc domain giả mạo (`neu.edu.vn.evil.com`), hàm chấm điểm của bộ đánh giá; API (câu hỏi rỗng/quá dài,
lỗi cấu hình, lỗi bất ngờ không lộ chi tiết nội bộ, giới hạn số session). Mỗi lỗi tìm được khi tự review
đều có 1 test hồi quy, đã kiểm chứng test **fail trên code cũ** và pass trên code mới.

## Đảm bảo "quy chế trước, web sau" bằng code

Ban đầu thứ tự ưu tiên chỉ nằm trong prompt, và khi thử thì model **bỏ qua** bước tra quy chế với câu hỏi
về học phí. Đã thử đặt ngưỡng điểm tương đồng để chặn web, nhưng đo thực tế thì điểm của câu hỏi trong
quy chế (0.736–0.831) và ngoài quy chế (0.588–0.742) **chồng lấn nhau**, nên ngưỡng cứng sẽ chặn nhầm.
Giải pháp: mỗi lần gọi `search_web`, code **luôn tra quy chế trước** và đặt các đoạn quy chế lên đầu kết quả.

## Hạn chế đã biết

- **OCR bằng Tesseract kém hơn Gemini:** 14 trang bị Gemini chặn được OCR bằng Tesseract, có lỗi dấu ở tiêu
  đề và **bảng IELTS ở Điều 19 bị vỡ**. Bảng quy đổi ở Phụ lục 2A/2B (OCR bằng Gemini) vẫn đúng nên chatbot
  còn nguồn tốt; cần soát lại bằng tay các trang này.
- **Model nhỏ đôi khi thêm kiến thức chung** ("thông thường ở các trường...") dù prompt đã cấm; câu trả lời
  vẫn nói rõ quy chế không quy định. Cần đánh giá thêm chất lượng câu trả lời cuối (hiện chỉ đo retrieval).
- **Chậm (10–50 giây/câu)** do gói miễn phí của Gemini hay quá tải; đã có cơ chế tự thử lại.
- **Lịch sử hội thoại lưu trong RAM**, khởi động lại server là mất; chưa triển khai lên cloud.
- **Bộ đánh giá nhỏ** (25 câu, do người đã đọc văn bản viết) nên kết quả có thể lạc quan.

## Hướng phát triển

- Mở rộng bộ đánh giá bằng câu hỏi thật của sinh viên; đo thêm chất lượng câu trả lời (LLM-as-judge)
- Soát lại OCR các trang dùng Tesseract, nhất là các bảng
- Nạp thêm văn bản: quy định học bổng, đánh giá rèn luyện, quy chế công tác sinh viên
- Hybrid search (BM25 + embedding) khi số văn bản tăng lên
- Lưu lịch sử hội thoại vào database, triển khai lên cloud
