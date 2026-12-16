"""API web bằng FastAPI.

Chạy:  uvicorn app.main:app --reload
Mở:    http://127.0.0.1:8000        (giao diện chat)
       http://127.0.0.1:8000/docs   (tài liệu API tự sinh)
"""
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import agent, config

app = FastAPI(title="Trợ lý quy chế học vụ NEU")
log = logging.getLogger("uvicorn.error")


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    # Giới hạn độ dài: câu hỏi quá dài chỉ tốn hạn mức API, không giúp trả lời tốt hơn
    message: str = Field(max_length=2000)


class ResetRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)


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
    except RuntimeError as e:  # lỗi cấu hình: thiếu API key, chưa tạo chỉ mục...
        raise HTTPException(status_code=500, detail=str(e))
    except Exception:          # lỗi khác: ghi log đầy đủ cho mình, chỉ báo ngắn gọn cho người dùng
        log.exception("Lỗi khi trả lời câu hỏi")
        raise HTTPException(status_code=502, detail="Có lỗi khi gọi dịch vụ AI, bạn thử lại sau nhé.")


@app.post("/reset")
def reset(req: ResetRequest):
    agent.reset(req.session_id)
    return {"ok": True}
