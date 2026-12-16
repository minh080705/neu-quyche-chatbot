"""Bước 3: AI Agent.

Agent = LLM + các "công cụ" (tool) mà nó TỰ QUYẾT ĐỊNH khi nào gọi.
Ở đây agent có 3 công cụ:
  1. search_regulation: tra cứu quy chế (đây là phần RAG)
  2. search_web: tra cứu website chính thức của NEU / Bộ GD&ĐT (khi quy chế không có)
  3. calculate_gpa: tính điểm trung bình có trọng số theo tín chỉ
"""
import threading
import time
from collections import OrderedDict

from google.genai import errors, types

from app import config, web_search
from app.embeddings import get_client
from app.retriever import Retriever

SYSTEM_PROMPT = """Bạn là trợ lý tra cứu quy chế học vụ cho sinh viên Trường Đại học Kinh tế Quốc dân (NEU).

Quy tắc:
- Với mọi câu hỏi về học vụ, LUÔN gọi công cụ search_regulation trước.
- Chỉ dùng search_web khi search_regulation KHÔNG có thông tin cần thiết
  (ví dụ: học phí, học bổng, lịch thi, thông báo mới). Quy chế luôn được ưu tiên hơn web.
  Kết quả search_web có kèm "ĐOẠN QUY CHẾ LIÊN QUAN": nếu các đoạn này đã trả lời được, dùng chúng
  và trích nguồn quy chế; nếu quy chế và web mâu thuẫn, nói rõ và ưu tiên quy chế.
- Chỉ trả lời dựa trên nội dung công cụ trả về. Không tự bịa con số, mốc điểm hay thời hạn.
  KHÔNG dùng kiến thức chung hay "thông lệ ở các trường" để lấp chỗ trống: phần nào nguồn không nói,
  hãy nói thẳng là chưa tìm thấy. Chỉ trích những link xuất hiện trong kết quả công cụ.
- Nếu các nguồn đưa ra NHIỀU con số khác nhau (ví dụ điểm chuẩn theo từng phương thức xét tuyển,
  học phí theo từng chương trình), liệt kê đủ kèm điều kiện của từng con số, KHÔNG tự chọn một số.
- Ghi nguồn cuối câu trả lời:
  + Từ quy chế: (Nguồn: <tên file>, <Điều X>, trang <N>)
  + Từ web: (Nguồn web: <link>) và nhắc sinh viên kiểm tra lại vì thông tin trên web có thể đã thay đổi.
- Nếu cả hai công cụ đều không có thông tin, nói rõ là không tìm thấy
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
    return _format_regulation(_get_retriever().search(query))


def _format_regulation(results: list[dict]) -> str:
    blocks = []
    for r in results:
        where = f"{r['source']}"
        if r.get("article"):
            where += f", {r['article']}"
        if r.get("page"):
            where += f", trang {r['page']}"
        blocks.append(f"[{where}]\n{r['text']}")
    return "\n\n---\n\n".join(blocks)


# ---- Công cụ 2: tra cứu web chính thống -------------------------------------
def search_web(query: str) -> str:
    """Tìm thông tin trên website chính thức của NEU, Bộ GD&ĐT, Chính phủ.
    Chỉ dùng khi search_regulation không có thông tin (học phí, học bổng, lịch thi, thông báo...).

    Args:
        query: Nội dung cần tìm, ví dụ "học phí Đại học Kinh tế Quốc dân năm học 2026-2027".

    Returns:
        Các đoạn trích từ website kèm link nguồn.
    """
    # "Quy chế trước, web sau" được ĐẢM BẢO bằng code, không chỉ dựa vào lời dặn trong prompt:
    # model đôi khi gọi thẳng search_web, nên ở đây luôn tra quy chế trước và đặt lên đầu.
    regulation = _format_regulation(_get_retriever().search(query, top_k=3))
    parts = ["## ĐOẠN QUY CHẾ LIÊN QUAN (ưu tiên dùng nếu đã trả lời được câu hỏi)\n" + regulation]

    if not config.TAVILY_API_KEY:
        parts.append("## WEB\nTính năng tra cứu web chưa được cấu hình (thiếu TAVILY_API_KEY).")
        return "\n\n".join(parts)
    try:
        results = web_search.search_web(query)
    except Exception as e:  # lỗi mạng / hết hạn mức -> báo cho model, không làm sập chatbot
        results = None
        parts.append(f"## WEB\nKhông tra cứu web được lúc này ({type(e).__name__}).")
    if results is not None:
        web = "\n\n---\n\n".join(f"[{r['title']}]({r['url']})\n{r['content']}" for r in results)
        parts.append("## KẾT QUẢ WEB (nguồn chính thống)\n"
                     + (web or "Không tìm thấy kết quả trên các website chính thống."))
    return "\n\n".join(parts)


# ---- Công cụ 3: tính toán ----------------------------------------------------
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
    if any(c <= 0 for c in credits):
        return "Lỗi: số tín chỉ của mỗi học phần phải lớn hơn 0."
    if any(g < 0 for g in grades):
        return "Lỗi: điểm không được âm."
    total_credits = sum(credits)
    avg = sum(g * c for g, c in zip(grades, credits)) / total_credits
    return f"Điểm trung bình = {avg:.2f} trên tổng {total_credits} tín chỉ."


# ---- Quản lý hội thoại ------------------------------------------------------
# Lưu trong RAM, tối đa MAX_SESSIONS cuộc trò chuyện: quá số này thì bỏ cuộc lâu không dùng nhất
# (kiểu LRU), để không ai có thể làm đầy bộ nhớ bằng cách tạo vô số session_id.
MAX_SESSIONS = 200
_sessions: "OrderedDict[str, tuple]" = OrderedDict()
_sessions_lock = threading.Lock()


def _get_session(session_id: str):
    """Trả về (chat, lock) của session; tạo mới nếu chưa có."""
    with _sessions_lock:
        if session_id in _sessions:
            _sessions.move_to_end(session_id)  # vừa dùng -> đưa về cuối (mới nhất)
        else:
            _sessions[session_id] = (_new_chat(), threading.Lock())
            if len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)  # bỏ session cũ nhất
        return _sessions[session_id]


def _new_chat():
    return get_client().chats.create(
        model=config.CHAT_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[search_regulation, search_web, calculate_gpa],
            temperature=0.2,  # thấp -> trả lời ổn định, ít "sáng tạo" lung tung
        ),
    )


def ask(session_id: str, message: str) -> str:
    """Gửi câu hỏi; SDK tự lo việc model gọi tool rồi trả lời tiếp."""
    chat, lock = _get_session(session_id)
    attempts = 4
    with lock:  # 2 request cùng lúc của 1 session không được chen vào lịch sử hội thoại của nhau
        for attempt in range(attempts):
            try:
                response = chat.send_message(message)
                return response.text or "Xin lỗi, mình chưa trả lời được câu này."
            except errors.APIError as e:
                # 429 = vượt giới hạn gói miễn phí, 5xx = máy chủ quá tải/lỗi tạm thời -> thử lại
                if e.code != 429 and e.code < 500:
                    raise
            except RuntimeError:
                raise                  # lỗi cấu hình (thiếu key, chưa có chỉ mục) -> báo ngay
            except Exception:
                pass                   # lỗi mạng tạm thời -> thử lại
            if attempt < attempts - 1:
                time.sleep(3 * (attempt + 1))
    return "Hệ thống AI đang quá tải, bạn vui lòng thử lại sau ít phút."


def reset(session_id: str) -> None:
    with _sessions_lock:
        _sessions.pop(session_id, None)
