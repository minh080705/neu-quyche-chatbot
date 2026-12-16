"""API web bằng FastAPI.

Chạy:  uvicorn app.main:app --reload
Mở:    http://127.0.0.1:8000        (giao diện chat)
       http://127.0.0.1:8000/docs   (tài liệu API tự sinh)
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import agent, config

app = FastAPI(title="Trợ lý quy chế học vụ NEU")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str


@app.get("/")
def home():
    return FileResponse(config.ROOT_DIR / "static" / "index.html")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi đang trống")
    try:
        return ChatResponse(answer=agent.ask(req.session_id, req.message))
    except RuntimeError as e:  # thiếu API key hoặc chưa tạo chỉ mục
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reset")
def reset(req: ChatRequest):
    agent.reset(req.session_id)
    return {"ok": True}
