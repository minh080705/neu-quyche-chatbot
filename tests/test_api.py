"""Test API FastAPI, giả lập agent (không gọi Gemini thật)."""
import pytest
from fastapi.testclient import TestClient

from app import agent, main

client = TestClient(main.app)


@pytest.fixture
def fake_ask(monkeypatch):
    calls = []

    def _fake(session_id, message):
        calls.append((session_id, message))
        return "trả lời giả"

    monkeypatch.setattr(agent, "ask", _fake)
    return calls


def test_chat_tra_loi_binh_thuong(fake_ask):
    r = client.post("/chat", json={"session_id": "s1", "message": "Điều kiện tốt nghiệp?"})
    assert r.status_code == 200 and r.json() == {"answer": "trả lời giả"}


def test_chat_cau_hoi_rong(fake_ask):
    r = client.post("/chat", json={"session_id": "s1", "message": "   "})
    assert r.status_code == 400 and not fake_ask


def test_chat_cau_hoi_qua_dai_bi_chan_truoc_khi_goi_ai(fake_ask):
    r = client.post("/chat", json={"session_id": "s1", "message": "a" * 2001})
    assert r.status_code == 422 and not fake_ask


def test_loi_cau_hinh_bao_ro_nguyen_nhan(monkeypatch):
    def _boom(*_):
        raise RuntimeError("Chưa có GEMINI_API_KEY trong file .env")
    monkeypatch.setattr(agent, "ask", _boom)
    r = client.post("/chat", json={"session_id": "s1", "message": "hi"})
    assert r.status_code == 500 and "GEMINI_API_KEY" in r.json()["detail"]


def test_loi_bat_ngo_khong_lo_chi_tiet_noi_bo(monkeypatch):
    def _boom(*_):
        raise ValueError("chi tiết nội bộ")
    monkeypatch.setattr(agent, "ask", _boom)
    r = client.post("/chat", json={"session_id": "s1", "message": "hi"})
    assert r.status_code == 502 and "chi tiết nội bộ" not in r.json()["detail"]


def test_reset_chi_can_session_id():
    r = client.post("/reset", json={"session_id": "s1"})
    assert r.status_code == 200


def test_so_session_bi_gioi_han(monkeypatch):
    monkeypatch.setattr(agent, "_new_chat", lambda: object())
    monkeypatch.setattr(agent, "MAX_SESSIONS", 3)
    agent._sessions.clear()
    for i in range(5):
        agent._get_session(f"s{i}")
    assert list(agent._sessions) == ["s2", "s3", "s4"]   # 2 session cũ nhất bị bỏ
    agent._get_session("s2")                              # dùng lại s2 -> thành mới nhất
    agent._get_session("s5")
    assert list(agent._sessions) == ["s4", "s2", "s5"]
    agent._sessions.clear()
