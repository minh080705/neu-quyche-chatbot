"""Đánh giá phần TÌM KIẾM (retrieval) của RAG.

Chạy:  python -m eval.evaluate_retrieval

Ý tưởng: với mỗi câu hỏi trong eval/questions.json, ta biết trước câu trả lời nằm ở Điều nào.
Gọi retriever lấy top-5 đoạn, xem đoạn đúng đứng ở vị trí thứ mấy.

Các chỉ số:
- Hit@k : tỉ lệ câu hỏi có ít nhất 1 đoạn đúng nằm trong top-k kết quả.
- MRR   : trung bình của 1/vị_trí_đúng_đầu_tiên (đúng ở vị trí 1 -> 1.0, vị trí 2 -> 0.5,
          không có trong top-k -> 0). MRR cao = đoạn đúng thường nằm trên cùng.

Chỉ đo phần tìm kiếm, KHÔNG gọi LLM -> rẻ, nhanh, kết quả ổn định giữa các lần chạy.
"""
import json
import sys
from pathlib import Path

from app.retriever import Retriever

EVAL_DIR = Path(__file__).resolve().parent
TOP_K = 5
# Trang 1-2 là Quyết định ban hành, cũng có "Điều 1, 2, 3" nhưng KHÔNG phải nội dung quy chế
FIRST_REGULATION_PAGE = 3


def first_correct_rank(results: list[dict], expected: list[str]) -> int | None:
    """Vị trí (tính từ 1) của đoạn đúng đầu tiên; None nếu không có trong top-k."""
    for rank, r in enumerate(results, start=1):
        if r["article"] in expected and (r["page"] or 0) >= FIRST_REGULATION_PAGE:
            return rank
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    retriever = Retriever()

    rows = []
    for q in questions:
        results = retriever.search(q["question"], top_k=TOP_K)
        rank = first_correct_rank(results, q["expected"])
        rows.append({**q, "rank": rank, "got": [r["article"] for r in results]})

    n = len(rows)
    hit = {k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in (1, 3, 5)}
    mrr = sum(1 / r["rank"] for r in rows if r["rank"]) / n

    lines = [
        f"Số câu hỏi: {n}",
        "",
        "| Chỉ số | Kết quả |",
        "|---|---|",
        *(f"| Hit@{k} | {hit[k]:.0%} |" for k in (1, 3, 5)),
        f"| MRR | {mrr:.2f} |",
        "",
        "| # | Câu hỏi | Điều đúng | Vị trí | Top-5 tìm được |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, start=1):
        rank = r["rank"] or "✗"
        lines.append(f"| {i} | {r['question']} | {', '.join(r['expected'])} | {rank} | {', '.join(map(str, r['got']))} |")

    report = "\n".join(lines)
    print(report)
    (EVAL_DIR / "results.md").write_text("# Kết quả đánh giá retrieval\n\n" + report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
