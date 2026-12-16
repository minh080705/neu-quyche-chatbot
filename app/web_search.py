"""Tra cứu web trên các nguồn chính thống, dùng Tavily (API tìm kiếm dành cho AI agent).

Vì sao cần: quy chế đào tạo không có thông tin học phí, học bổng, lịch thi...
Vì sao chỉ tìm trên vài domain: tránh việc chatbot lấy thông tin từ diễn đàn, báo lá cải.
"""
from urllib.parse import urlparse

from app import config

# Chỉ tin các website chính thức của trường và cơ quan nhà nước
TRUSTED_DOMAINS = [
    "neu.edu.vn",          # gồm cả các trang con: daotao.neu.edu.vn, ...
    "moet.gov.vn",         # Bộ Giáo dục và Đào tạo
    "chinhphu.vn",         # Cổng thông tin Chính phủ, văn bản pháp luật
]

_client = None


def _get_client():
    global _client
    if _client is None:
        from tavily import TavilyClient
        _client = TavilyClient(api_key=config.TAVILY_API_KEY)
    return _client


def _is_trusted(url: str) -> bool:
    """Kiểm tra lại lần nữa: link phải thuộc một domain tin cậy (kể cả trang con)."""
    host = urlparse(url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in TRUSTED_DOMAINS)


def search_web(query: str) -> list[dict]:
    """Trả về các kết quả {title, url, content} từ nguồn chính thống."""
    resp = _get_client().search(
        query,
        max_results=5,
        include_domains=TRUSTED_DOMAINS,  # bộ lọc phía Tavily
    )
    results = []
    for r in resp.get("results", []):
        if _is_trusted(r["url"]):          # bộ lọc phía mình, phòng khi Tavily trả nhầm
            results.append({"title": r["title"], "url": r["url"], "content": r["content"]})
    return results
