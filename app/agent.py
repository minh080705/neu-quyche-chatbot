"""Bước 3: AI Agent.

Agent = LLM + các "công cụ" (tool) mà nó TỰ QUYẾT ĐỊNH khi nào gọi.
Ở đây agent có 2 công cụ:
  1. search_regulation: tra cứu quy chế (đây là phần RAG)
  2. calculate_gpa: tính điểm trung bình có trọng số theo tín chỉ
"""
import time

from google.genai import errors, types

from app import config
from app.embeddings import get_client
from app.retriever import Retriever

SYSTEM_PROMPT = """Bạn là trợ lý tra cứu quy chế học vụ cho sinh viên Trường Đại học Kinh tế Quốc dân (NEU).

Quy tắc:
- Với mọi câu hỏi về quy chế, LUÔN gọi công cụ search_regulation trước khi trả lời.
- Chỉ trả lời dựa trên nội dung công cụ trả về. Không tự bịa con số, mốc điểm hay thời hạn.
- Cuối câu trả lời, ghi nguồn dạng: (Nguồn: <tên file>, <Điều X>, trang <N>).
- Nếu tài liệu không có thông tin, nói rõ là không tìm thấy trong quy chế đã nạp
  và gợi ý sinh viên hỏi Phòng Đào tạo / cố vấn học tập.
- Khi sinh viên đưa điểm và số tín chỉ để tính trung bình, dùng công cụ calculate_gpa.
  Không tự quy đổi điểm chữ sang thang 4 nếu quy chế không nêu rõ cách quy đổi.
- Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu.
"""

_retriever = None


def _get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


# ---- Công cụ 1: RAG ---------------------------------------------------------
# Docstring + type hint bên dưới được SDK đọc để mô tả công cụ cho model,
# nên cần viết rõ ràng.
def search_regulation(query: str) -> str:
    """Tìm các đoạn liên quan trong quy chế học vụ NEU.

    Args:
        query: Câu hỏi hoặc từ khóa cần tra cứu, ví dụ "điều kiện tốt nghiệp".

    Returns:
        Các đoạn trích quy chế kèm nguồn (file, Điều, trang).
    """
    results = _get_retriever().search(query)
    blocks = []
    for r in results:
        where = f"{r['source']}"
        if r.get("article"):
            where += f", {r['article']}"
        if r.get("page"):
            where += f", trang {r['page']}"
        blocks.append(f"[{where}]\n{r['text']}")
    return "\n\n---\n\n".join(blocks)


# ---- Công cụ 2: tính toán ----------------------------------------------------
def calculate_gpa(grades: list[float], credits: list[int]) -> str:
    """Tính điểm trung bình có trọng số theo số tín chỉ.

    Args:
        grades: Danh sách điểm từng học phần (cùng một thang điểm).
        credits: Danh sách số tín chỉ tương ứng, cùng thứ tự với grades.

    Returns:
        Điểm trung bình và tổng số tín chỉ.
    """
    if len(grades) != len(credits) or not grades:
        return "Lỗi: số lượng điểm và số tín chỉ phải bằng nhau và khác 0."
    total_credits = sum(credits)
    avg = sum(g * c for g, c in zip(grades, credits)) / total_credits
    return f"Điểm trung bình = {avg:.2f} trên tổng {total_credits} tín chỉ."


# ---- Quản lý hội thoại ------------------------------------------------------
_sessions = {}


def _new_chat():
    return get_client().chats.create(
        model=config.CHAT_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[search_regulation, calculate_gpa],
            temperature=0.2,  # thấp -> trả lời ổn định, ít "sáng tạo" lung tung
        ),
    )


def ask(session_id: str, message: str) -> str:
    """Gửi câu hỏi; SDK tự lo việc model gọi tool rồi trả lời tiếp."""
    chat = _sessions.get(session_id)
    if chat is None:
        chat = _sessions[session_id] = _new_chat()
    for attempt in range(4):
        try:
            response = chat.send_message(message)
            return response.text or "Xin lỗi, mình chưa trả lời được câu này."
        except errors.APIError as e:
            # 503 = model đang quá tải, 429 = vượt giới hạn gói miễn phí -> chờ rồi thử lại
            if e.code not in (429, 503):
                raise
            time.sleep(3 * (attempt + 1))
    return "Hệ thống AI đang quá tải, bạn vui lòng thử lại sau ít phút."


def reset(session_id: str) -> None:
    _sessions.pop(session_id, None)
