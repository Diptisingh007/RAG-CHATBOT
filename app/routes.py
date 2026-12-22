from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.chat import answer

router = APIRouter()


# --- request / response models ---

class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


# --- routes ---

@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        reply = answer(question)
        return ChatResponse(answer=reply)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))